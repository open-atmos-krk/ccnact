"""
populates README.md file with up-to-date output from `help(parcel)`
"""

import contextlib
import io
import re
from pathlib import Path

from ccnact import parcel

README = Path(__file__).resolve().parents[1] / "README.md"

START = "<!-- BEGIN AUTO-GENERATED HELP -->"
END = "<!-- END AUTO-GENERATED HELP -->"

buffer = io.StringIO()

with contextlib.redirect_stdout(buffer):
    help(parcel)
help_text = buffer.getvalue()

# Wrap output in a Markdown code block
generated = f"\n```text\n{help_text}```\n"

pattern = re.compile(
    re.escape(START) + r".*?" + re.escape(END),
    re.DOTALL,
)

replacement = f"{START}{generated}{END}"

readme = README.read_text()

updated = pattern.sub(replacement, readme)

if updated == readme:
    if START not in readme or END not in readme:
        raise RuntimeError("README markers not found")

README.write_text(updated)
