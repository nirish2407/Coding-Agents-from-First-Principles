"""Discover and load the coding agent's bundled skills."""

from __future__ import annotations

import re
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent / "skills"
SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def available_skills() -> dict[str, str]:
    """Return names and descriptions from bundled skill frontmatter."""
    skills: dict[str, str] = {}
    if not SKILLS_DIR.is_dir():
        return skills
    for path in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        name = path.parent.name
        if not SKILL_NAME.fullmatch(name) or not path.resolve().is_relative_to(SKILLS_DIR):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        if not lines or lines[0] != "---" or "---" not in lines[1:]:
            continue
        fields = lines[1:lines.index("---", 1)]
        metadata = dict(line.split(": ", 1) for line in fields if ": " in line)
        if metadata.get("name") == name and metadata.get("description"):
            skills[name] = metadata["description"]
    return skills


def load_skill(name: str) -> str:
    """Read a discovered skill by name."""
    if name not in available_skills():
        raise ValueError(f"Unknown skill {name!r}.")
    return (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
