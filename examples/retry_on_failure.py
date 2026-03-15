"""
examples/retry_on_failure.py
-----------------------------
Demonstrates the RetryParser with a simulated "bad then good" LLM callable.

The fake LLM returns broken JSON on the first two calls and valid JSON on
the third, showing that RetryParser correctly issues correction prompts and
ultimately succeeds.

Run from the project root:

    python examples/retry_on_failure.py
"""

from __future__ import annotations

import json
from typing import Iterator

from pydantic import BaseModel

from structured_output_parser import StructuredOutputParser
from structured_output_parser.retry import RetryParser


# ---------------------------------------------------------------------------
# Pydantic model for the expected output
# ---------------------------------------------------------------------------

class WeatherReport(BaseModel):
    city: str
    temperature_celsius: float
    condition: str
    humidity_percent: int


# ---------------------------------------------------------------------------
# Simulated LLM responses
# ---------------------------------------------------------------------------

_LLM_RESPONSES: list[str] = [
    # Attempt 2 correction: LLM returns JSON with trailing comma
    '{"city": "London", "temperature_celsius": 18.5, "condition": "Cloudy",}',
    # Attempt 3 correction: LLM returns valid JSON
    '{"city": "London", "temperature_celsius": 18.5, "condition": "Cloudy", "humidity_percent": 72}',
]

_response_iter: Iterator[str] = iter(_LLM_RESPONSES)


def fake_llm(prompt: str) -> str:
    """
    Simulated LLM callable.

    Prints a summary of the correction prompt it received, then returns
    the next pre-baked response.
    """
    # Show a truncated version of the prompt so the user can see it
    preview = prompt[:120].replace("\n", " ")
    print(f"\n  [fake_llm] Received correction prompt: {preview!r}...")
    response = next(_response_iter)
    print(f"  [fake_llm] Returning: {response!r}")
    return response


# ---------------------------------------------------------------------------
# Demo 1 — RetryParser with a Pydantic schema
# ---------------------------------------------------------------------------

def demo_retry_with_pydantic() -> None:
    print("=" * 60)
    print("DEMO 1 — RetryParser + Pydantic model")
    print("=" * 60)

    # Initial bad output: missing required field 'humidity_percent' and has prose
    initial_output = (
        "Sure! Here is the weather for London today:\n"
        '{"city": "London", "temperature_celsius": 18.5, "condition": "Cloudy"}'
    )

    retry_parser = RetryParser(max_retries=3, verbose=True)
    report = retry_parser.parse_with_retry(
        text=initial_output,
        schema=WeatherReport,
        llm_fn=fake_llm,
    )

    print(f"\nFinal result: {report}")
    print(f"\nAttempt log ({len(retry_parser.get_attempts())} total):")
    for attempt in retry_parser.get_attempts():
        print(f"  {attempt}")
    print()


# ---------------------------------------------------------------------------
# Demo 2 — StructuredOutputParser.parse_with_retry (high-level API)
# ---------------------------------------------------------------------------

# Reset the fake LLM iterator for the second demo
_LLM_RESPONSES_2: list[str] = [
    # Still broken: single-quoted keys
    "{'name': 'Widget Pro', 'price': 29.99, 'in_stock': True}",
    # Valid JSON
    '{"name": "Widget Pro", "price": 29.99, "in_stock": true}',
]
_iter2: Iterator[str] = iter(_LLM_RESPONSES_2)


class ProductListing(BaseModel):
    name: str
    price: float
    in_stock: bool


def fake_llm_2(prompt: str) -> str:
    preview = prompt[:80].replace("\n", " ")
    print(f"\n  [fake_llm_2] Correction prompt: {preview!r}...")
    response = next(_iter2)
    print(f"  [fake_llm_2] Returning: {response!r}")
    return response


def demo_high_level_retry() -> None:
    print("=" * 60)
    print("DEMO 2 — StructuredOutputParser.parse_with_retry (high-level)")
    print("=" * 60)

    parser = StructuredOutputParser.from_model(ProductListing)

    # First attempt: LLM returns Python-style dict (not valid JSON)
    initial = "{'name': 'Widget Pro', 'price': 29.99, 'in_stock': True}"

    product = parser.parse_with_retry(
        text=initial,
        llm_fn=fake_llm_2,
        max_retries=3,
    )
    print(f"\nFinal result: {product}")
    print()


# ---------------------------------------------------------------------------
# Demo 3 — No LLM callable: single attempt only
# ---------------------------------------------------------------------------

def demo_single_attempt_no_llm() -> None:
    print("=" * 60)
    print("DEMO 3 — Single attempt (no llm_fn), valid JSON")
    print("=" * 60)

    valid_json = '{"city": "Tokyo", "temperature_celsius": 22.1, "condition": "Sunny", "humidity_percent": 55}'

    retry_parser = RetryParser(max_retries=3)
    report = retry_parser.parse_with_retry(
        text=valid_json,
        schema=WeatherReport,
        llm_fn=None,  # no retries possible
    )
    print(f"Result on first attempt: {report}")
    print(f"Attempts made: {len(retry_parser.get_attempts())}")
    print()


# ---------------------------------------------------------------------------
# Demo 4 — Exhausted retries (intentional failure)
# ---------------------------------------------------------------------------

def demo_exhausted_retries() -> None:
    print("=" * 60)
    print("DEMO 4 — Exhausted retries (intentional failure)")
    print("=" * 60)

    def always_bad_llm(prompt: str) -> str:
        return "Sorry, I cannot produce JSON right now."

    retry_parser = RetryParser(max_retries=2, verbose=True)
    try:
        retry_parser.parse_with_retry(
            text="Not JSON at all.",
            schema=None,
            llm_fn=always_bad_llm,
        )
    except RuntimeError as exc:
        print(f"\nCaught expected error: {exc}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo_retry_with_pydantic()
    demo_high_level_retry()
    demo_single_attempt_no_llm()
    demo_exhausted_retries()
    print("All retry demos complete.")
