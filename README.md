## 💖 Support This Project — Donations Keep It Free!

Built for the developer and AI agent community. If this saved you hours of work, please consider donating:

- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

# structured-output-parser

A robust structured output parser for LLMs — enforce JSON schemas, retry on bad output, and validate with Pydantic models.

LLMs are non-deterministic. Even well-prompted models emit trailing commas, smart quotes, prose wrappers, truncated objects, or entirely wrong formats. This library handles all of it.

---

## Features

- **StructuredOutputParser** — parse JSON from raw LLM text, strip markdown fences, return typed Pydantic instances
- **JSONFixer** — heuristic repair: trailing commas, curly quotes, single-quoted keys, truncated objects, embedded code fences
- **SchemaEnforcer** — derive JSON Schemas from Pydantic models, generate prompt instructions, validate data
- **RetryParser** — automatically retry LLM calls with targeted correction prompts until valid output is received
- **OutputValidator** — validate, coerce, and introspect validation errors against Pydantic models
- **OutputFormats** — prompt templates and parsers for JSON, YAML, CSV, Markdown tables, and key-value pairs

---

## Installation

```bash
pip install pydantic>=2.0
git clone https://github.com/DarnOsint/structured-output-parser.git
cd structured-output-parser
pip install -r requirements.txt
```

---

## Quick Start

### Parse JSON from messy LLM output

```python
from structured_output_parser import StructuredOutputParser
from pydantic import BaseModel

class User(BaseModel):
    name: str
    age: int
    email: str

raw = """
Sure! Here is the user data:

```json
{
    "name": "Alice",
    "age": "30",
    "email": "alice@example.com",
}
```
"""

parser = StructuredOutputParser.from_model(User)
user = parser.parse(raw)
print(user.name, user.age)  # Alice 30
```

### Retry on bad output

```python
from structured_output_parser.retry import RetryParser
from pydantic import BaseModel

class Report(BaseModel):
    city: str
    temperature_celsius: float
    condition: str

def my_llm(prompt: str) -> str:
    # your API call here
    ...

retry_parser = RetryParser(max_retries=3, verbose=True)
report = retry_parser.parse_with_retry(
    text=raw_llm_response,
    schema=Report,
    llm_fn=my_llm,
)
```

### Fix JSON manually

```python
from structured_output_parser import JSONFixer

bad = '{"name": "Alice", "scores": [98, 95, 87,],}'
fixed = JSONFixer.fix_all(bad)
# '{"name": "Alice", "scores": [98, 95, 87]}'
```

### Generate prompt instructions

```python
from structured_output_parser import SchemaEnforcer
from pydantic import BaseModel

class Product(BaseModel):
    name: str
    price: float
    in_stock: bool

enforcer = SchemaEnforcer.from_pydantic(Product)
print(enforcer.generate_prompt_instruction())
```

### Parse multiple output formats

```python
from structured_output_parser import OutputFormats

csv_text = "name,score\nAlice,95\nBob,82"
rows = OutputFormats.CSV.parse(csv_text)

md_text = "| Name | Score |\n| --- | --- |\n| Alice | 95 |"
rows = OutputFormats.MARKDOWN_TABLE.parse(md_text)

kv_text = "host: localhost\nport: 5432"
config = OutputFormats.KEY_VALUE.parse(kv_text)
```

---

## Module Reference

### `StructuredOutputParser`

| Method | Description |
|---|---|
| `parse(text, model)` | Extract JSON, apply fixes, return Pydantic instance or dict |
| `parse_json(text)` | Extract and parse JSON, return dict/list |
| `parse_list(text)` | Parse and assert result is a list |
| `parse_with_retry(text, model, llm_fn, max_retries)` | Parse with automatic LLM retries |
| `from_model(model)` | Class factory: create parser pre-bound to a model |

### `JSONFixer`

| Method | Description |
|---|---|
| `fix_trailing_commas(text)` | Remove commas before `}` or `]` |
| `fix_quotes(text)` | Normalise curly/smart quotes to ASCII `"` |
| `fix_truncated(text)` | Append missing closing braces/brackets |
| `extract_json_block(text)` | Strip prose and markdown fences |
| `fix_all(text)` | Apply all fixers in sequence |
| `try_parse(text)` | Fix and parse, return `None` on failure |

### `SchemaEnforcer`

| Method | Description |
|---|---|
| `from_pydantic(model)` | Build enforcer from a Pydantic model |
| `from_json_schema(schema)` | Build enforcer from a raw JSON Schema dict/string |
| `generate_prompt_instruction(schema)` | Return prompt instruction string |
| `validate(data, schema)` | Validate data, return parsed object |

### `RetryParser`

| Method | Description |
|---|---|
| `parse_with_retry(text, schema, llm_fn, max_retries)` | Retry until valid or exhausted |
| `build_correction_prompt(text, error)` | Build a targeted correction prompt |
| `get_attempts()` | Return list of `AttemptRecord` objects |

### `OutputValidator`

| Method | Description |
|---|---|
| `validate(data, model)` | Validate data against model, raise on failure |
| `get_errors(data, model)` | Return list of error dicts without raising |
| `coerce(data, model)` | Validate with type coercion enabled |
| `is_valid(data, model)` | Return True/False, never raises |

### `OutputFormats`

| Format | `parse()` returns | Prompt template method |
|---|---|---|
| `JSON` | `dict` / `list` | `prompt_template()` |
| `YAML` | `dict` / `list` | `prompt_template()` |
| `CSV` | `list[dict]` | `prompt_template(columns=[...])` |
| `MARKDOWN_TABLE` | `list[dict]` | `prompt_template(columns=[...])` |
| `KEY_VALUE` | `dict` | `prompt_template(keys=[...])` |

---

## Examples

```bash
python examples/parse_structured.py
python examples/retry_on_failure.py
```

---

## Requirements

- Python 3.10+
- `pydantic >= 2.0`
- `pyyaml` (optional, for YAML format support)

---

## License

MIT License — Copyright (c) 2025 DarnOsint

See [LICENSE](LICENSE) for full terms.
