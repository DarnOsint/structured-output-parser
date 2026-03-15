"""
formats.py
----------
OutputFormats: prompt templates and parsing helpers for the five canonical
structured-output formats LLMs are asked to emit.
"""

from __future__ import annotations

import csv
import io
import json
import re
from enum import Enum
from typing import Any, Optional


class OutputFormats(str, Enum):
    """
    Enumeration of supported structured output formats.

    Each member is also a string (the format name) so it can be used
    as a dict key or in f-strings directly.
    """

    JSON = "json"
    YAML = "yaml"
    CSV = "csv"
    MARKDOWN_TABLE = "markdown_table"
    KEY_VALUE = "key_value"

    # ------------------------------------------------------------------
    # Prompt templates
    # ------------------------------------------------------------------

    def prompt_template(
        self,
        schema_hint: Optional[str] = None,
        *,
        columns: Optional[list[str]] = None,
        keys: Optional[list[str]] = None,
    ) -> str:
        """
        Return a prompt instruction snippet for this format.

        Parameters
        ----------
        schema_hint:
            Optional description or schema to embed in the instruction
            (used for JSON / YAML).
        columns:
            Column names for CSV / MARKDOWN_TABLE formats.
        keys:
            Key names for KEY_VALUE format.

        Returns
        -------
        str
            Ready-to-use prompt instruction string.
        """
        if self == OutputFormats.JSON:
            return _JSON_TEMPLATE.format(schema=schema_hint or "<schema>")

        if self == OutputFormats.YAML:
            return _YAML_TEMPLATE.format(schema=schema_hint or "<schema>")

        if self == OutputFormats.CSV:
            cols = ", ".join(columns) if columns else "col1, col2, col3"
            return _CSV_TEMPLATE.format(columns=cols)

        if self == OutputFormats.MARKDOWN_TABLE:
            cols = " | ".join(columns) if columns else "Column1 | Column2 | Column3"
            sep = " | ".join(["---"] * (len(columns) if columns else 3))
            return _MARKDOWN_TABLE_TEMPLATE.format(columns=cols, separator=sep)

        if self == OutputFormats.KEY_VALUE:
            example_keys = keys or ["key1", "key2", "key3"]
            example_lines = "\n".join(f"{k}: <value>" for k in example_keys)
            return _KEY_VALUE_TEMPLATE.format(example=example_lines)

        raise NotImplementedError(f"No template for format: {self}")

    # ------------------------------------------------------------------
    # Parsers
    # ------------------------------------------------------------------

    def parse(self, text: str) -> Any:
        """
        Parse *text* as this format and return a Python object.

        Parameters
        ----------
        text:
            Raw LLM output in the expected format.

        Returns
        -------
        Any
            * JSON → ``dict`` or ``list``
            * YAML → ``dict`` or ``list``
            * CSV → ``list[dict]`` (DictReader rows)
            * MARKDOWN_TABLE → ``list[dict]``
            * KEY_VALUE → ``dict``

        Raises
        ------
        ValueError
            If parsing fails.
        """
        if self == OutputFormats.JSON:
            return _parse_json(text)
        if self == OutputFormats.YAML:
            return _parse_yaml(text)
        if self == OutputFormats.CSV:
            return _parse_csv(text)
        if self == OutputFormats.MARKDOWN_TABLE:
            return _parse_markdown_table(text)
        if self == OutputFormats.KEY_VALUE:
            return _parse_key_value(text)
        raise NotImplementedError(f"No parser for format: {self}")

    # ------------------------------------------------------------------
    # Class-level helpers
    # ------------------------------------------------------------------

    @classmethod
    def detect(cls, text: str) -> Optional["OutputFormats"]:
        """
        Heuristically detect the format of *text*.

        Returns
        -------
        OutputFormats | None
            The detected format, or ``None`` if detection fails.
        """
        stripped = text.strip()

        # JSON: starts with { or [
        if stripped.startswith(("{", "[")):
            return cls.JSON

        # Markdown code-fenced JSON
        if re.search(r"```(?:json)", stripped, re.IGNORECASE):
            return cls.JSON

        # YAML: contains --- or key: value without = sign
        if stripped.startswith("---") or re.search(
            r"^[a-zA-Z_][a-zA-Z0-9_]*:\s+\S", stripped, re.MULTILINE
        ):
            return cls.YAML

        # Markdown table: contains |
        if "|" in stripped and re.search(r"\|[-:]+\|", stripped):
            return cls.MARKDOWN_TABLE

        # CSV: first line contains commas, no colons
        first_line = stripped.split("\n")[0]
        if "," in first_line and ":" not in first_line:
            return cls.CSV

        # Key-value: lines look like "key: value" or "key = value"
        if re.search(r"^\s*\w[\w\s]*[=:]\s*.+", stripped, re.MULTILINE):
            return cls.KEY_VALUE

        return None

    @classmethod
    def all_formats(cls) -> list["OutputFormats"]:
        """Return a list of all defined formats."""
        return list(cls)


# ---------------------------------------------------------------------------
# Prompt templates (module-level strings)
# ---------------------------------------------------------------------------

_JSON_TEMPLATE = """\
Respond ONLY with a valid JSON object.
Do NOT include any explanation, prose, or markdown fences.
Your output must conform to the following schema:

{schema}

Return the JSON directly."""

_YAML_TEMPLATE = """\
Respond ONLY with valid YAML.
Do NOT include any explanation or additional prose.
Your output must represent the following structure:

{schema}

Return the YAML directly, starting with '---' on the first line."""

_CSV_TEMPLATE = """\
Respond ONLY with valid CSV data (comma-separated values).
The first row MUST be the header row with exactly these columns:

{columns}

Do NOT include any explanation, markdown, or surrounding text.
Return only the CSV rows."""

_MARKDOWN_TABLE_TEMPLATE = """\
Respond ONLY with a Markdown table.
The table MUST have exactly these columns:

| {columns} |
| {separator} |

Do NOT include any explanation or surrounding text.
Return only the Markdown table."""

_KEY_VALUE_TEMPLATE = """\
Respond ONLY with key-value pairs, one per line.
Use the format:  key: value

Example:
{example}

Do NOT include any explanation, markdown, or surrounding text."""


# ---------------------------------------------------------------------------
# Internal parsers
# ---------------------------------------------------------------------------

def _parse_json(text: str) -> Any:
    from .fixer import JSONFixer
    fixed = JSONFixer.fix_all(text)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse as JSON: {exc}") from exc


def _parse_yaml(text: str) -> Any:
    try:
        import yaml  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required for YAML parsing: pip install pyyaml"
        ) from exc

    # Strip markdown fences if present
    text = re.sub(r"```(?:yaml)?\s*", "", text, flags=re.IGNORECASE).strip()
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse as YAML: {exc}") from exc


def _parse_csv(text: str) -> list[dict[str, str]]:
    # Strip markdown fences
    text = re.sub(r"```(?:csv)?\s*", "", text, flags=re.IGNORECASE).strip()
    reader = csv.DictReader(io.StringIO(text))
    try:
        rows = list(reader)
    except csv.Error as exc:
        raise ValueError(f"Failed to parse as CSV: {exc}") from exc
    if not rows:
        raise ValueError("CSV parsing produced no rows")
    return rows


def _parse_markdown_table(text: str) -> list[dict[str, str]]:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    # Find header line (contains |)
    header_idx = next(
        (i for i, ln in enumerate(lines) if "|" in ln), None
    )
    if header_idx is None:
        raise ValueError("No Markdown table header found")

    header_line = lines[header_idx]
    headers = [h.strip() for h in header_line.strip("|").split("|")]
    headers = [h for h in headers if h]

    rows: list[dict[str, str]] = []
    for line in lines[header_idx + 1 :]:
        if re.match(r"^\|?[-:| ]+\|?$", line):
            continue  # separator row
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        row = {headers[i]: cells[i] if i < len(cells) else "" for i in range(len(headers))}
        rows.append(row)

    return rows


def _parse_key_value(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Support both "key: value" and "key = value"
        match = re.match(r"^([^:=]+?)\s*[:=]\s*(.*)$", line)
        if match:
            key = match.group(1).strip()
            value = match.group(2).strip()
            result[key] = value
    if not result:
        raise ValueError("Key-value parsing produced no pairs")
    return result
