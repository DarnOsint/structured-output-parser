"""
schema.py
---------
SchemaEnforcer: build, describe, and validate against JSON Schemas derived
from Pydantic models or raw JSON Schema dicts.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Type

from pydantic import BaseModel, ValidationError


class SchemaEnforcer:
    """
    Utility for deriving JSON Schemas from Pydantic models and for producing
    LLM prompt instructions that coerce the model into emitting conformant
    output.

    Typical usage::

        from pydantic import BaseModel
        from structured_output_parser.schema import SchemaEnforcer

        class User(BaseModel):
            name: str
            age: int
            email: str

        enforcer = SchemaEnforcer.from_pydantic(User)
        print(enforcer.generate_prompt_instruction())
        # → "You must respond with valid JSON that matches the following schema…"

        result = enforcer.validate({"name": "Alice", "age": 30, "email": "a@b.com"})
        # → {"name": "Alice", "age": 30, "email": "a@b.com"}  (validated dict)
    """

    def __init__(
        self,
        schema: dict[str, Any],
        pydantic_model: Optional[Type[BaseModel]] = None,
    ) -> None:
        self._schema = schema
        self._pydantic_model = pydantic_model

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_pydantic(cls, model: Type[BaseModel]) -> "SchemaEnforcer":
        """
        Build a :class:`SchemaEnforcer` from a Pydantic model class.

        Parameters
        ----------
        model:
            Any ``pydantic.BaseModel`` subclass.

        Returns
        -------
        SchemaEnforcer
            Instance backed by the model's JSON Schema and retaining a
            reference to the model for Pydantic-powered validation.
        """
        schema = model.model_json_schema()
        return cls(schema=schema, pydantic_model=model)

    @classmethod
    def from_json_schema(cls, schema: dict[str, Any] | str) -> "SchemaEnforcer":
        """
        Build a :class:`SchemaEnforcer` from a raw JSON Schema.

        Parameters
        ----------
        schema:
            Either a ``dict`` representing a JSON Schema, or a JSON string
            that will be parsed into one.

        Returns
        -------
        SchemaEnforcer
            Instance backed by the provided schema (no Pydantic model).

        Raises
        ------
        ValueError
            If *schema* is a string and cannot be parsed as JSON.
        TypeError
            If *schema* is neither a ``dict`` nor a ``str``.
        """
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON schema string: {exc}") from exc
        if not isinstance(schema, dict):
            raise TypeError(
                f"schema must be a dict or JSON string, got {type(schema).__name__}"
            )
        return cls(schema=schema)

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def generate_prompt_instruction(
        self,
        schema: Optional[dict[str, Any]] = None,
        *,
        include_examples: bool = True,
    ) -> str:
        """
        Generate a prompt instruction block that tells an LLM to respond with
        JSON conforming to the schema.

        Parameters
        ----------
        schema:
            Override the enforcer's own schema (useful for one-off rendering).
        include_examples:
            When ``True`` (default) a minimal skeleton / example object is
            appended to the instruction to guide the model further.

        Returns
        -------
        str
            Multi-line instruction string ready to be injected into a prompt.
        """
        target_schema = schema if schema is not None else self._schema
        schema_str = json.dumps(target_schema, indent=2)

        lines = [
            "You MUST respond with valid JSON that strictly conforms to the "
            "following JSON Schema.",
            "Do NOT include any text, explanation, or markdown outside of the "
            "JSON object.",
            "Do NOT wrap the JSON in code fences.",
            "",
            "JSON Schema:",
            "```json",
            schema_str,
            "```",
        ]

        if include_examples:
            example = self._build_skeleton(target_schema)
            if example:
                lines += [
                    "",
                    "Example of the expected output shape (values are illustrative):",
                    "```json",
                    json.dumps(example, indent=2),
                    "```",
                ]

        return "\n".join(lines)

    def validate(
        self,
        data: Any,
        schema: Optional[dict[str, Any]] = None,
    ) -> Any:
        """
        Validate *data* against the schema.

        If the enforcer was created with :meth:`from_pydantic`, Pydantic's
        validation is used (richer error messages).  Otherwise a lightweight
        structural check is performed.

        Parameters
        ----------
        data:
            A ``dict``, ``list``, or JSON string to validate.
        schema:
            Override the enforcer's schema for this call.

        Returns
        -------
        Any
            The validated (and possibly coerced by Pydantic) data.

        Raises
        ------
        ValidationError
            Pydantic validation error (when a model is available).
        ValueError
            Structural mismatch when no Pydantic model is available.
        """
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Input is not valid JSON: {exc}") from exc

        if self._pydantic_model is not None and schema is None:
            # Use Pydantic for authoritative validation
            return self._pydantic_model.model_validate(data)

        target_schema = schema if schema is not None else self._schema
        self._structural_validate(data, target_schema)
        return data

    @property
    def schema(self) -> dict[str, Any]:
        """Return the underlying JSON Schema dict."""
        return self._schema

    @property
    def pydantic_model(self) -> Optional[Type[BaseModel]]:
        """Return the Pydantic model, if one was provided."""
        return self._pydantic_model

    def schema_json(self, indent: int = 2) -> str:
        """Return the JSON Schema as a pretty-printed JSON string."""
        return json.dumps(self._schema, indent=indent)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _structural_validate(
        self, data: Any, schema: dict[str, Any], path: str = "$"
    ) -> None:
        """
        Perform a lightweight structural validation against *schema*.

        Supports: ``type``, ``properties``, ``required``, ``items``,
        ``enum``, ``minimum`` / ``maximum``, ``minLength`` / ``maxLength``.
        """
        schema_type = schema.get("type")

        # --- type check ---
        _type_map = {
            "object": dict,
            "array": list,
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "null": type(None),
        }
        if schema_type and schema_type in _type_map:
            expected = _type_map[schema_type]
            if not isinstance(data, expected):
                raise ValueError(
                    f"[{path}] Expected type '{schema_type}', "
                    f"got '{type(data).__name__}'"
                )

        # --- enum ---
        if "enum" in schema and data not in schema["enum"]:
            raise ValueError(
                f"[{path}] Value {data!r} not in enum {schema['enum']}"
            )

        # --- object properties ---
        if schema_type == "object" or "properties" in schema:
            required = schema.get("required", [])
            for field in required:
                if field not in data:
                    raise ValueError(f"[{path}] Missing required field '{field}'")
            for key, sub_schema in schema.get("properties", {}).items():
                if key in data:
                    self._structural_validate(data[key], sub_schema, f"{path}.{key}")

        # --- array items ---
        if schema_type == "array" and "items" in schema:
            for idx, item in enumerate(data):
                self._structural_validate(item, schema["items"], f"{path}[{idx}]")

        # --- string constraints ---
        if schema_type == "string" and isinstance(data, str):
            if "minLength" in schema and len(data) < schema["minLength"]:
                raise ValueError(
                    f"[{path}] String length {len(data)} < minLength {schema['minLength']}"
                )
            if "maxLength" in schema and len(data) > schema["maxLength"]:
                raise ValueError(
                    f"[{path}] String length {len(data)} > maxLength {schema['maxLength']}"
                )

        # --- numeric constraints ---
        if schema_type in ("integer", "number") and isinstance(data, (int, float)):
            if "minimum" in schema and data < schema["minimum"]:
                raise ValueError(
                    f"[{path}] Value {data} < minimum {schema['minimum']}"
                )
            if "maximum" in schema and data > schema["maximum"]:
                raise ValueError(
                    f"[{path}] Value {data} > maximum {schema['maximum']}"
                )

    @staticmethod
    def _build_skeleton(schema: dict[str, Any]) -> Optional[dict | list]:
        """
        Build a minimal skeleton object from a JSON Schema for use in prompts.
        Returns ``None`` if the schema is too complex to sketch simply.
        """
        _example_values: dict[str, Any] = {
            "string": "example",
            "integer": 0,
            "number": 0.0,
            "boolean": True,
            "null": None,
        }
        schema_type = schema.get("type", "object")

        if schema_type == "object":
            result: dict[str, Any] = {}
            for key, sub in schema.get("properties", {}).items():
                sub_type = sub.get("type", "string")
                if sub_type in _example_values:
                    result[key] = _example_values[sub_type]
                elif sub_type == "array":
                    result[key] = []
                elif sub_type == "object":
                    result[key] = {}
                else:
                    result[key] = None
            return result or None

        if schema_type == "array":
            items = schema.get("items", {})
            item_type = items.get("type", "string")
            return [_example_values.get(item_type, None)]

        return None
