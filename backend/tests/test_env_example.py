"""Keeps .env.example and Settings in sync: every documented variable is a real
setting, every setting is documented, and every variable has its own comment."""

import re
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"
CONFIG = Path(__file__).resolve().parents[1] / "app" / "config.py"
VAR_RE = re.compile(r"^#?\s?([A-Z][A-Z0-9_]+)=")


def _fields() -> set[str]:
    """Field names declared on the Settings class (everything before its first method)."""
    text = CONFIG.read_text()
    body = text[text.index("class Settings("):]
    body = body[: body.index("    def ")]
    return set(re.findall(r"^    ([a-z][a-z0-9_]+): ", body, re.M))


def _documented() -> set[str]:
    return {m.group(1).lower() for line in EXAMPLE.read_text().splitlines() if (m := VAR_RE.match(line))}


def test_every_documented_variable_is_a_setting():
    assert _documented() - _fields() == set()


def test_every_setting_is_documented():
    assert _fields() - _documented() == set()


def test_every_variable_has_a_comment_above_it():
    lines = EXAMPLE.read_text().splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^[A-Z][A-Z0-9_]+=", line):
            j = i - 1
            while j >= 0 and re.match(r"^[A-Z][A-Z0-9_]+=", lines[j]):
                j -= 1  # grouped variables share one comment block
            assert j >= 0 and lines[j].startswith("#"), f"no comment above {line.split('=')[0]}"


def test_no_inline_comments_after_values():
    for line in EXAMPLE.read_text().splitlines():
        if re.match(r"^[A-Z][A-Z0-9_]+=", line):
            assert " #" not in line, f"inline comment: {line}"
