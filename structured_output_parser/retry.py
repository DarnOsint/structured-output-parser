"""
retry.py
--------
RetryParser: orchestrate multi-attempt LLM calls to obtain valid structured
output, building increasingly detailed correction prompts on each failure.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from .fixer import JSONFixer
from .validator import OutputValidator

T = TypeVar("T", bound=BaseModel)

# Type alias for an LLM callable: accepts a prompt string, returns a string.
LLMCallable = Callable[[str], str]


class AttemptRecord:
    """Stores the details of one parse/validation attempt."""

    def __init__(
        self,
        attempt_number: int,
        raw_input: str,
        prompt_sent: str,
        raw_response: str,
        parsed_data: Optional[Any],
        error: Optional[str],
        success: bool,
        elapsed_ms: float,
    ) -> None:
        self.attempt_number = attempt_number
        self.raw_input = raw_input
        self.prompt_sent = prompt_sent
        self.raw_response = raw_response
        self.parsed_data = parsed_data
        self.error = error
        self.success = success
        self.elapsed_ms = elapsed_ms

    def __repr__(self) -> str:
        status = "OK" if self.success else f"FAIL({self.error})"
        return (
            f"<AttemptRecord #{self.attempt_number} {status} "
            f"{self.elapsed_ms:.1f}ms>"
        )


class RetryParser:
    """
    Retry-aware parser that calls an LLM function until it produces output
    that can be parsed *and* validated against a schema / Pydantic model.

    Parameters
    ----------
    max_retries:
        Maximum number of LLM calls (default 3).  The first attempt uses
        the original text; subsequent attempts use correction prompts.
    backoff_seconds:
        Optional pause between attempts (default 0 — no sleep).
    verbose:
        When ``True``, print attempt progress to stdout.

    Example::

        from structured_output_parser.retry import RetryParser

        def my_llm(prompt: str) -> str:
            # call your LLM API here
            ...

        parser = RetryParser(max_retries=3)
        result = parser.parse_with_retry(
            text="Sure! Here is what you asked: {name: 'Alice', age: 30}",
            schema={"type": "object", "properties": {"name": {"type": "string"},
                                                      "age": {"type": "integer"}},
                    "required": ["name", "age"]},
            llm_fn=my_llm,
        )
    """

    def __init__(
        self,
        max_retries: int = 3,
        backoff_seconds: float = 0.0,
        verbose: bool = False,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._verbose = verbose
        self._attempts: list[AttemptRecord] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_with_retry(
        self,
        text: str,
        schema: Optional[dict[str, Any] | Type[BaseModel]] = None,
        llm_fn: Optional[LLMCallable] = None,
        max_retries: Optional[int] = None,
    ) -> Any:
        """
        Parse *text* with automatic retries.

        On the first attempt, ``text`` is treated as the LLM's raw response
        and passed through :class:`~structured_output_parser.fixer.JSONFixer`.
        On subsequent attempts, ``llm_fn`` (if provided) is called with a
        correction prompt and the new response is parsed.

        Parameters
        ----------
        text:
            The initial raw LLM output to parse.
        schema:
            Either a JSON Schema dict or a Pydantic model class.  When
            provided, each parsed result is validated against the schema.
            Validation failure triggers a retry.
        llm_fn:
            Callable that accepts a prompt string and returns an LLM
            response string.  Required for retries beyond the first attempt.
        max_retries:
            Override the instance-level ``max_retries`` for this call.

        Returns
        -------
        Any
            Parsed (and optionally validated) Python object.

        Raises
        ------
        RuntimeError
            If all attempts are exhausted without a valid parse.
        """
        self._attempts = []
        retries = max_retries if max_retries is not None else self._max_retries
        current_text = text
        last_error: str = "unknown error"

        for attempt_num in range(1, retries + 1):
            start = time.monotonic()
            prompt_sent = current_text
            error_str: Optional[str] = None
            parsed: Optional[Any] = None
            success = False

            try:
                parsed = self._parse_and_validate(current_text, schema)
                success = True
            except (json.JSONDecodeError, ValueError, ValidationError, TypeError) as exc:
                error_str = str(exc)
                last_error = error_str

            elapsed = (time.monotonic() - start) * 1000

            record = AttemptRecord(
                attempt_number=attempt_num,
                raw_input=text if attempt_num == 1 else current_text,
                prompt_sent=prompt_sent,
                raw_response=current_text,
                parsed_data=parsed,
                error=error_str,
                success=success,
                elapsed_ms=elapsed,
            )
            self._attempts.append(record)

            if self._verbose:
                print(f"[RetryParser] Attempt {attempt_num}/{retries}: {record}")

            if success:
                return parsed

            # Prepare next attempt
            if attempt_num < retries:
                if llm_fn is None:
                    # No LLM callable — cannot improve; stop retrying
                    break
                correction_prompt = self.build_correction_prompt(current_text, last_error)
                if self._backoff_seconds > 0:
                    time.sleep(self._backoff_seconds)
                current_text = llm_fn(correction_prompt)

        raise RuntimeError(
            f"RetryParser exhausted {retries} attempt(s). "
            f"Last error: {last_error}"
        )

    def build_correction_prompt(self, bad_output: str, error: str) -> str:
        """
        Build a correction prompt to send back to the LLM after a failed
        parse or validation attempt.

        The prompt includes:

        * The original bad output (truncated to 2000 chars for brevity).
        * The exact error message.
        * Clear instructions to return ONLY valid JSON.

        Parameters
        ----------
        bad_output:
            The raw response that failed to parse / validate.
        error:
            The error message produced by the parser or validator.

        Returns
        -------
        str
            A prompt string suitable for passing to an LLM callable.
        """
        truncated = bad_output[:2000] + ("..." if len(bad_output) > 2000 else "")
        return (
            "Your previous response could not be parsed as valid JSON.\n\n"
            f"Error: {error}\n\n"
            f"Your previous response was:\n```\n{truncated}\n```\n\n"
            "Please respond ONLY with valid JSON. "
            "Do not include any explanation, prose, or markdown fences. "
            "Return the JSON object directly.\n\n"
            "Corrected JSON:"
        )

    def get_attempts(self) -> list[AttemptRecord]:
        """
        Return the list of :class:`AttemptRecord` objects from the most
        recent :meth:`parse_with_retry` call.

        Returns
        -------
        list[AttemptRecord]
            Ordered list of attempts (first to last).
        """
        return list(self._attempts)

    def last_attempt(self) -> Optional[AttemptRecord]:
        """Return the most recent attempt record, or ``None``."""
        return self._attempts[-1] if self._attempts else None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_and_validate(
        self,
        text: str,
        schema: Optional[dict[str, Any] | Type[BaseModel]],
    ) -> Any:
        """
        Run JSONFixer, parse JSON, then optionally validate.

        Raises
        ------
        json.JSONDecodeError
            If the text cannot be parsed as JSON after fixing.
        ValidationError
            If Pydantic validation fails.
        ValueError
            If structural schema validation fails.
        """
        fixed = JSONFixer.fix_all(text)
        data = json.loads(fixed)

        if schema is None:
            return data

        # Pydantic model
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            return OutputValidator.coerce(data, schema)

        # JSON Schema dict — lightweight structural validation
        from .schema import SchemaEnforcer
        enforcer = SchemaEnforcer.from_json_schema(schema)
        return enforcer.validate(data)
