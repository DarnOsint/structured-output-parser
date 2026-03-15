"""
fixer.py
--------
JSONFixer: heuristic repairs for malformed JSON strings commonly produced
by language models — trailing commas, smart quotes, truncated objects, and
embedded code-fence blocks.
"""

from __future__ import annotations

import re
import json
from typing import Optional


class JSONFixer:
    """
    Collection of static repair methods for malformed LLM JSON output.

    Each method accepts a raw string and returns a (potentially repaired)
    string.  Methods are composable — pass the result of one into another.

    Typical usage::

        text = JSONFixer.extract_json_block(raw)
        text = JSONFixer.fix_quotes(text)
        text = JSONFixer.fix_trailing_commas(text)
        text = JSONFixer.fix_truncated(text)
        data = json.loads(text)
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def fix_trailing_commas(text: str) -> str:
        """
        Remove trailing commas before closing braces / brackets.

        Handles patterns like::

            {"key": "value",}
            [1, 2, 3,]
            {"a": 1, "b": [1, 2,], "c": 3,}

        Parameters
        ----------
        text:
            Raw (possibly broken) JSON string.

        Returns
        -------
        str
            JSON string with trailing commas removed.
        """
        # Remove commas immediately before ] or }
        # Use a loop to handle nested cases (e.g. ,\n  ,\n})
        pattern = re.compile(r",\s*([}\]])")
        previous = None
        while previous != text:
            previous = text
            text = pattern.sub(r"\1", text)
        return text

    @staticmethod
    def fix_quotes(text: str) -> str:
        """
        Normalise quotation marks to plain ASCII double-quotes.

        LLMs sometimes emit typographic / curly quotes (\\u201c / \\u201d)
        or single-quoted keys.  This method converts:

        * ``\\u2018`` / ``\\u2019``  (left/right single quotation marks)
        * ``\\u201c`` / ``\\u201d``  (left/right double quotation marks)
        * Single-quoted JSON keys and string values to double-quoted ones
          (heuristic — may mis-fire on strings that contain apostrophes).

        Parameters
        ----------
        text:
            Raw string possibly containing non-standard quotes.

        Returns
        -------
        str
            String with quotation marks normalised to ``"``.
        """
        # Replace typographic quotes with ASCII equivalents
        text = text.replace("\u2018", "'").replace("\u2019", "'")
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("\u00ab", '"').replace("\u00bb", '"')  # «»

        # Attempt to convert single-quoted JSON to double-quoted JSON.
        # Strategy: replace 'key' and 'value' patterns that are clearly
        # JSON identifiers or simple strings.
        # This regex matches: 'content' where content has no embedded single
        # quotes (conservative approach).
        text = re.sub(
            r"(?<![\\])'([^'\\]*)'",
            lambda m: '"' + m.group(1) + '"',
            text,
        )
        return text

    @staticmethod
    def fix_truncated(text: str) -> str:
        """
        Attempt to close truncated JSON objects and arrays.

        When an LLM response is cut off mid-generation the JSON will be
        incomplete.  This method appends missing closing characters by
        counting unmatched ``{`` / ``[`` delimiters (respecting strings).

        The heuristic:

        1. Walk the string tracking open ``{`` / ``[`` on a stack.
        2. Skip characters inside quoted strings (handle ``\\`` escapes).
        3. After the walk, append the required closing characters in
           reverse-stack order.

        Parameters
        ----------
        text:
            Potentially truncated JSON string.

        Returns
        -------
        str
            JSON string with appended closing delimiters (best-effort).
        """
        text = text.rstrip()
        stack: list[str] = []
        in_string = False
        escape_next = False

        for ch in text:
            if escape_next:
                escape_next = False
                continue
            if ch == "\\" and in_string:
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if stack and stack[-1] == ch:
                    stack.pop()

        # If we are still inside a string, close it first
        if in_string:
            text += '"'

        # Append missing closing delimiters
        while stack:
            text += stack.pop()

        return text

    @staticmethod
    def extract_json_block(text: str) -> str:
        """
        Extract the first JSON object or array from ``text``.

        LLMs often wrap JSON in markdown code fences or surround it with
        prose.  This method tries, in order:

        1. Strip a ``\`\`\`json ... \`\`\`` or ``\`\`\` ... \`\`\`` fence.
        2. Find the first ``{`` or ``[`` and return the substring from that
           character to the end (letting :meth:`fix_truncated` close it).
        3. Return the original string unchanged if nothing is found.

        Parameters
        ----------
        text:
            Raw LLM response that may contain JSON somewhere inside it.

        Returns
        -------
        str
            The extracted JSON substring, or *text* if nothing was found.
        """
        if not text:
            return text

        # 1. Markdown code fence (```json ... ``` or ``` ... ```)
        fence_match = re.search(
            r"```(?:json)?\s*\n?([\s\S]*?)```",
            text,
            re.IGNORECASE,
        )
        if fence_match:
            candidate = fence_match.group(1).strip()
            if candidate:
                return candidate

        # 2. Inline code block (`{...}`)
        inline_match = re.search(r"`(\{[\s\S]*?\}|\[[\s\S]*?\])`", text)
        if inline_match:
            return inline_match.group(1).strip()

        # 3. Find first { or [ and return from there
        for i, ch in enumerate(text):
            if ch in "{[":
                return text[i:]

        # 4. Nothing found — return original
        return text

    # ------------------------------------------------------------------
    # Convenience: run all fixers in sequence
    # ------------------------------------------------------------------

    @classmethod
    def fix_all(cls, text: str) -> str:
        """
        Apply all fixers in the recommended order and return the result.

        Order: extract → fix_quotes → fix_trailing_commas → fix_truncated

        Parameters
        ----------
        text:
            Raw LLM output.

        Returns
        -------
        str
            Best-effort repaired JSON string.
        """
        text = cls.extract_json_block(text)
        text = cls.fix_quotes(text)
        text = cls.fix_trailing_commas(text)
        text = cls.fix_truncated(text)
        return text

    @classmethod
    def try_parse(cls, text: str) -> Optional[dict | list]:
        """
        Apply all fixers then attempt ``json.loads``.

        Returns
        -------
        dict | list | None
            Parsed Python object, or *None* if parsing still fails.
        """
        try:
            return json.loads(cls.fix_all(text))
        except (json.JSONDecodeError, ValueError):
            return None
