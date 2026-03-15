"""
validator.py
------------
OutputValidator: validate, introspect errors, coerce, and check Pydantic models
against raw data dicts produced by LLM output parsing.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class OutputValidator:
    """
    Thin wrapper around Pydantic v2 validation with convenience helpers.

    All methods are static / class-level; no instance state is required.

    Example::

        from pydantic import BaseModel
        from structured_output_parser.validator import OutputValidator

        class Person(BaseModel):
            name: str
            age: int

        data = {"name": "Alice", "age": "30"}   # age is a string

        person = OutputValidator.coerce(data, Person)   # age coerced to int
        print(person.name, person.age)                  # Alice 30
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def validate(data: Any, model: Type[T]) -> T:
        """
        Validate *data* against *model* and return a model instance.

        Parameters
        ----------
        data:
            A ``dict``, ``str`` (JSON), or any mapping accepted by Pydantic.
        model:
            A Pydantic ``BaseModel`` subclass.

        Returns
        -------
        T
            A fully validated instance of *model*.

        Raises
        ------
        ValidationError
            If *data* does not conform to the model's schema.
        TypeError
            If *data* cannot be interpreted as a mapping.
        """
        data = OutputValidator._coerce_input(data)
        return model.model_validate(data)

    @staticmethod
    def get_errors(data: Any, model: Type[T]) -> list[dict[str, Any]]:
        """
        Return a list of validation error details without raising.

        Each item in the returned list is a dict with keys:

        * ``loc`` — tuple of field names / indices identifying the location
        * ``msg`` — human-readable error message
        * ``type`` — Pydantic error type string
        * ``input`` — the value that failed validation

        Parameters
        ----------
        data:
            Input data (dict, JSON string, or mapping).
        model:
            A Pydantic ``BaseModel`` subclass.

        Returns
        -------
        list[dict]
            Empty list if validation succeeds; list of error dicts otherwise.
        """
        try:
            data = OutputValidator._coerce_input(data)
            model.model_validate(data)
            return []
        except ValidationError as exc:
            return [
                {
                    "loc": e["loc"],
                    "msg": e["msg"],
                    "type": e["type"],
                    "input": e.get("input"),
                }
                for e in exc.errors()
            ]
        except (TypeError, ValueError) as exc:
            return [{"loc": (), "msg": str(exc), "type": "type_error", "input": data}]

    @staticmethod
    def coerce(data: Any, model: Type[T]) -> T:
        """
        Validate *data* with Pydantic's ``from_attributes`` and type-coercion
        enabled — identical to :meth:`validate` but also accepts ORM-like
        objects and performs best-effort type coercion (e.g. ``"30"`` → ``30``
        for an ``int`` field).

        Parameters
        ----------
        data:
            Input data.
        model:
            A Pydantic ``BaseModel`` subclass.

        Returns
        -------
        T
            A validated (and possibly coerced) instance of *model*.

        Raises
        ------
        ValidationError
            If data still does not conform after coercion attempts.
        """
        data = OutputValidator._coerce_input(data)
        # model_validate with strict=False (default) already coerces;
        # from_attributes=True additionally supports ORM objects.
        return model.model_validate(data, from_attributes=True)

    @staticmethod
    def is_valid(data: Any, model: Type[T]) -> bool:
        """
        Return ``True`` if *data* is valid against *model*, ``False`` otherwise.

        Never raises.

        Parameters
        ----------
        data:
            Input data.
        model:
            A Pydantic ``BaseModel`` subclass.

        Returns
        -------
        bool
        """
        try:
            OutputValidator._coerce_input(data)
            OutputValidator.validate(data, model)
            return True
        except (ValidationError, TypeError, ValueError):
            return False

    @staticmethod
    def schema_json(model: Type[BaseModel], indent: int = 2) -> str:
        """
        Return the JSON Schema for *model* as a pretty-printed string.

        Parameters
        ----------
        model:
            A Pydantic ``BaseModel`` subclass.
        indent:
            JSON indentation level.

        Returns
        -------
        str
            JSON Schema string.
        """
        return json.dumps(model.model_json_schema(), indent=indent)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_input(data: Any) -> Any:
        """
        If *data* is a JSON string, parse it first.  Otherwise return as-is.
        """
        if isinstance(data, str):
            try:
                return json.loads(data)
            except (json.JSONDecodeError, ValueError):
                # Not valid JSON — let Pydantic raise a meaningful error
                return data
        return data
