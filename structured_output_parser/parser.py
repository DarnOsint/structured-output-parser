"""
parser.py
---------
StructuredOutputParser: the main entry-point for parsing LLM output into
typed Python objects.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional, Type, TypeVar

from pydantic import BaseModel

from .fixer import JSONFixer
from .validator import OutputValidator

T = TypeVar("T", bound=BaseModel)

# Type alias for an LLM callable: accepts a prompt string, returns a string.
LLMCallable = Callable[[str], str]


class StructuredOutputParser:
    """
    High-level parser that converts raw LLM text output into structured
    Python objects, optionally validated with Pydantic models.

    All methods are available as instance methods (with optional constructor-
    level defaults) *or* as convenience class-level factory calls.

    Parameters
    ----------
    default_model:
        A Pydantic model to use when *model* is omitted in method calls.
    strict:
        When ``True``, ``json.loads`` is called without the JSONFixer as a
        first attempt; the fixer is only applied on failure.  When ``False``
        (default), the fixer is always applied first.

    Example::

        from pydantic import BaseModel
        from structured_output_parser import StructuredOutputParser

        class Product(BaseModel):
            name: str
            price: float
            in_stock: bool

        parser = StructuredOutputParser()
        product = parser.parse(
            '```json\\n{"name": "Widget", "price": 9.99, "in_stock": true}\\n```',
            model=Product,
        )
        print(product.name, product.price)
    """

    def __init__(
        self,
        default_model: Optional[Type[BaseModel]] = None,
        strict: bool = False,
    ) -> None:
        self._default_model = default_model
        self._strict = strict

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, text: str, model: Optional[Type[T]] = None) -> T | dict | list:
        """
        Parse *text* and return a validated model instance (or plain dict/list).

        The following steps are performed:

        1. Extract the JSON block from *text* (strips markdown fences, prose).
        2. Apply heuristic JSON fixes (quotes, trailing commas, truncation).
        3. Run ``json.loads``.
        4. If *model* (or ``self.default_model``) is provided, validate with
           Pydantic and return a model instance.
        5. Otherwise return the raw Python ``dict`` or ``list``.

        Parameters
        ----------
        text:
            Raw LLM output string.
        model:
            Pydantic model class to validate and coerce the parsed data into.
            Falls back to ``self.default_model`` if not provided.

        Returns
        -------
        T | dict | list
            A Pydantic model instance if *model* is provided, otherwise a
            plain Python object.

        Raises
        ------
        ValueError
            If the text cannot be parsed as JSON after all fixes.
        ValidationError
            If Pydantic validation fails.
        """
        effective_model = model or self._default_model
        data = self.parse_json(text)
        if effective_model is not None:
            return OutputValidator.coerce(data, effective_model)
        return data

    def parse_json(self, text: str) -> dict | list:
        """
        Extract and parse the first JSON structure in *text*.

        Applies :class:`~structured_output_parser.fixer.JSONFixer` to repair
        common LLM JSON errors before parsing.

        Parameters
        ----------
        text:
            Raw string possibly containing JSON (with or without prose).

        Returns
        -------
        dict | list
            Parsed Python object.

        Raises
        ------
        ValueError
            If no valid JSON can be extracted after applying all fixes.
        """
        # Strict mode: try clean parse first
        if self._strict:
            try:
                return json.loads(text.strip())
            except json.JSONDecodeError:
                pass

        fixed = JSONFixer.fix_all(text)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Could not parse JSON from text (after fixes): {exc}\n"
                f"Fixed text was: {fixed[:200]!r}"
            ) from exc

    def parse_list(self, text: str) -> list:
        """
        Parse *text* and assert the result is a JSON array.

        Parameters
        ----------
        text:
            Raw string containing a JSON array (possibly wrapped in fences).

        Returns
        -------
        list
            The parsed Python list.

        Raises
        ------
        ValueError
            If the parsed object is not a list, or if JSON parsing fails.
        """
        result = self.parse_json(text)
        if not isinstance(result, list):
            raise ValueError(
                f"Expected a JSON array but got {type(result).__name__}: "
                f"{json.dumps(result)[:100]}"
            )
        return result

    def parse_with_retry(
        self,
        text: str,
        model: Optional[Type[T]] = None,
        llm_fn: Optional[LLMCallable] = None,
        max_retries: int = 3,
    ) -> T | dict | list:
        """
        Parse *text* with automatic retries via :class:`~structured_output_parser.retry.RetryParser`.

        On the first attempt, ``text`` is parsed directly.  If parsing or
        validation fails and ``llm_fn`` is provided, a correction prompt is
        built and ``llm_fn`` is called up to ``max_retries - 1`` more times.

        Parameters
        ----------
        text:
            Raw LLM output to parse.
        model:
            Pydantic model class to validate against.  Falls back to
            ``self.default_model``.
        llm_fn:
            Callable ``(prompt: str) -> str`` used to re-query the LLM on
            correction attempts.  Without this, only one attempt is made.
        max_retries:
            Maximum total attempts (default 3).

        Returns
        -------
        T | dict | list
            Parsed (and optionally validated) Python object.

        Raises
        ------
        RuntimeError
            If all retries are exhausted without a successful parse.
        """
        from .retry import RetryParser

        effective_model = model or self._default_model
        retry_parser = RetryParser(max_retries=max_retries)
        return retry_parser.parse_with_retry(
            text=text,
            schema=effective_model,
            llm_fn=llm_fn,
            max_retries=max_retries,
        )

    # ------------------------------------------------------------------
    # Convenience class-level factory
    # ------------------------------------------------------------------

    @classmethod
    def from_model(cls, model: Type[BaseModel], strict: bool = False) -> "StructuredOutputParser":
        """
        Create a parser pre-configured for a specific Pydantic model.

        Parameters
        ----------
        model:
            Pydantic model class to use as the default validation target.
        strict:
            Passed through to the constructor.

        Returns
        -------
        StructuredOutputParser
        """
        return cls(default_model=model, strict=strict)

    @property
    def default_model(self) -> Optional[Type[BaseModel]]:
        """The default Pydantic model, if set."""
        return self._default_model

    @property
    def strict(self) -> bool:
        """Whether strict parsing mode is enabled."""
        return self._strict
