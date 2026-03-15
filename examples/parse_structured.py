"""
examples/parse_structured.py
-----------------------------
Demonstrates core parsing, schema enforcement, multi-format output, and
Pydantic validation using structured-output-parser.

Run from the project root:

    python examples/parse_structured.py
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from structured_output_parser import (
    OutputFormats,
    OutputValidator,
    SchemaEnforcer,
    StructuredOutputParser,
    JSONFixer,
)


# ---------------------------------------------------------------------------
# 1. Basic JSON parsing (no model)
# ---------------------------------------------------------------------------

def demo_basic_json() -> None:
    print("=" * 60)
    print("DEMO 1 — Basic JSON parsing (raw dict)")
    print("=" * 60)

    raw = """
    Sure! Here is the data you asked for:

    ```json
    {
        "name": "Alice",
        "age": 30,
        "email": "alice@example.com",
    }
    ```

    Let me know if you need anything else.
    """

    parser = StructuredOutputParser()
    data = parser.parse_json(raw)
    print(json.dumps(data, indent=2))
    print()


# ---------------------------------------------------------------------------
# 2. Pydantic model validation
# ---------------------------------------------------------------------------

class User(BaseModel):
    name: str
    age: int
    email: str
    is_admin: bool = False


def demo_pydantic_model() -> None:
    print("=" * 60)
    print("DEMO 2 — Pydantic model validation")
    print("=" * 60)

    # LLM emits age as a string — Pydantic will coerce it
    raw = '{"name": "Bob", "age": "25", "email": "bob@example.com"}'

    parser = StructuredOutputParser.from_model(User)
    user = parser.parse(raw)
    print(f"name={user.name!r}  age={user.age} (type={type(user.age).__name__})  "
          f"is_admin={user.is_admin}")
    print()


# ---------------------------------------------------------------------------
# 3. JSONFixer — repairing malformed LLM output
# ---------------------------------------------------------------------------

def demo_json_fixer() -> None:
    print("=" * 60)
    print("DEMO 3 — JSONFixer repairing malformed JSON")
    print("=" * 60)

    examples = {
        "Trailing commas": '{"a": 1, "b": [1, 2, 3,], "c": "hello",}',
        "Smart quotes":    '\u201cname\u201d: \u201cAlice\u201d',
        "Truncated":       '{"items": [{"id": 1, "val": "x"}, {"id": 2',
        "Prose + fences":  'Here you go:\n```json\n{"ok": true}\n```\nDone.',
    }

    for label, bad in examples.items():
        fixed = JSONFixer.fix_all(bad)
        try:
            parsed = json.loads(fixed)
            status = f"OK → {parsed}"
        except json.JSONDecodeError as exc:
            status = f"STILL BROKEN: {exc}"
        print(f"  [{label}] {status}")
    print()


# ---------------------------------------------------------------------------
# 4. SchemaEnforcer — generate prompt instructions
# ---------------------------------------------------------------------------

class Product(BaseModel):
    product_id: str = Field(..., description="Unique SKU")
    name: str
    price: float = Field(..., ge=0)
    tags: list[str] = []


def demo_schema_enforcer() -> None:
    print("=" * 60)
    print("DEMO 4 — SchemaEnforcer prompt instruction")
    print("=" * 60)

    enforcer = SchemaEnforcer.from_pydantic(Product)
    instruction = enforcer.generate_prompt_instruction()
    print(instruction)
    print()

    # Validate a dict
    data = {"product_id": "SKU-001", "name": "Widget", "price": 9.99}
    product = enforcer.validate(data)
    print(f"Validated product: {product}")
    print()


# ---------------------------------------------------------------------------
# 5. OutputFormats — CSV and Markdown table parsing
# ---------------------------------------------------------------------------

def demo_output_formats() -> None:
    print("=" * 60)
    print("DEMO 5 — OutputFormats (CSV and Markdown table)")
    print("=" * 60)

    csv_text = "name,score,grade\nAlice,95,A\nBob,82,B\nCarla,77,C"
    rows = OutputFormats.CSV.parse(csv_text)
    print("CSV rows:")
    for row in rows:
        print(" ", row)

    md_text = (
        "| Name  | Score | Grade |\n"
        "| ----- | ----- | ----- |\n"
        "| Alice |    95 |     A |\n"
        "| Bob   |    82 |     B |\n"
    )
    rows = OutputFormats.MARKDOWN_TABLE.parse(md_text)
    print("\nMarkdown table rows:")
    for row in rows:
        print(" ", row)

    kv_text = "host: localhost\nport: 5432\ndbname: mydb\nuser: admin"
    config = OutputFormats.KEY_VALUE.parse(kv_text)
    print("\nKey-value config:")
    print(" ", config)
    print()


# ---------------------------------------------------------------------------
# 6. OutputValidator — coercion and error introspection
# ---------------------------------------------------------------------------

class Order(BaseModel):
    order_id: int
    total: float
    status: str


def demo_output_validator() -> None:
    print("=" * 60)
    print("DEMO 6 — OutputValidator")
    print("=" * 60)

    raw_data = {"order_id": "42", "total": "19.95", "status": "pending"}

    print(f"is_valid (before coerce): {OutputValidator.is_valid(raw_data, Order)}")
    # Pydantic will coerce "42" → 42 and "19.95" → 19.95 with strict=False
    order = OutputValidator.coerce(raw_data, Order)
    print(f"After coerce: order_id={order.order_id}  total={order.total}")

    bad_data = {"order_id": "not-a-number", "total": "abc", "status": "x"}
    errors = OutputValidator.get_errors(bad_data, Order)
    print(f"\nErrors for bad data ({len(errors)} error(s)):")
    for err in errors:
        print(f"  loc={err['loc']}  msg={err['msg']}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo_basic_json()
    demo_pydantic_model()
    demo_json_fixer()
    demo_schema_enforcer()
    demo_output_formats()
    demo_output_validator()
    print("All demos complete.")
