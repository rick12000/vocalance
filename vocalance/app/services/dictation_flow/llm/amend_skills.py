from __future__ import annotations

import json
import re
from typing import Dict, List, Sequence

import yaml
from pydantic import BaseModel, ConfigDict

SKILL_SELECTION_SYSTEM_PROMPT = (
    "You select which optional skills apply to an amend request. "
    "Read the available skill descriptions, the TEXT TO TRANSFORM, and the USER PROMPT. "
    "Reply with ONLY a JSON array of 1-based integer skill numbers to apply (for example [1, 3]). "
    "If no skills apply, reply with []."
)

SKILL_PLACEHOLDER_EXAMPLE = (
    "---\n"
    "name: slack-update\n"
    "description: Use when turning notes into a concise Slack update.\n"
    "---\n\n"
    "Start with a one-line status.\n"
    "Keep it brief and avoid jargon."
)

SKILL_FORMAT_HINT = "YAML frontmatter (name + description), then instructions — see example below."

MAX_SKILL_NAME_LENGTH = 100
MAX_SKILL_DESCRIPTION_LENGTH = 500
MAX_SKILL_CONTENT_LENGTH = 16000

_JSON_ARRAY_RE = re.compile(r"\[[^\]]*\]")
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n(.*))?\Z", re.DOTALL)


class SkillParseError(ValueError):
    """Raised when a skill document is missing valid YAML frontmatter or body."""


class ParsedSkill(BaseModel):
    """Parsed YAML-frontmatter skill document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    content: str


class AmendSkill(BaseModel):
    """Immutable skill snapshot passed into a single Amend request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    description: str
    content: str


def parse_skill_document(raw_text: str) -> ParsedSkill:
    """Parse a markdown skill document with YAML frontmatter (``name``, ``description``) and body."""
    text = (raw_text or "").strip()
    if not text:
        raise SkillParseError("Skill text cannot be empty.")

    match = _FRONTMATTER_RE.match(text)
    if match is None:
        raise SkillParseError("Start with YAML frontmatter delimited by --- lines containing name and description.")

    raw_yaml, raw_body = match.group(1), match.group(2) or ""
    try:
        meta = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        raise SkillParseError(f"Invalid YAML frontmatter: {exc}") from exc

    if not isinstance(meta, dict):
        raise SkillParseError("YAML frontmatter must contain key-value pairs for name and description.")

    name = str(meta.get("name") or "").strip()
    description = str(meta.get("description") or "").strip()
    content = raw_body.strip()

    if not name:
        raise SkillParseError("Frontmatter must include a non-empty 'name'.")
    if not description:
        raise SkillParseError("Frontmatter must include a non-empty 'description'.")
    if not content:
        raise SkillParseError("Skill instructions below the frontmatter cannot be empty.")
    if len(name) > MAX_SKILL_NAME_LENGTH:
        raise SkillParseError(f"Skill name exceeds {MAX_SKILL_NAME_LENGTH} characters.")
    if len(description) > MAX_SKILL_DESCRIPTION_LENGTH:
        raise SkillParseError(f"Skill description exceeds {MAX_SKILL_DESCRIPTION_LENGTH} characters.")
    if len(content) > MAX_SKILL_CONTENT_LENGTH:
        raise SkillParseError(f"Skill instructions exceed {MAX_SKILL_CONTENT_LENGTH} characters.")

    return ParsedSkill(name=name, description=description, content=content)


def format_skill_document(name: str, description: str, content: str) -> str:
    """Serialize a skill back to canonical YAML-frontmatter markdown."""
    frontmatter = yaml.safe_dump(
        {"name": name.strip(), "description": description.strip()},
        sort_keys=False,
        allow_unicode=True,
    ).strip()
    return f"---\n{frontmatter}\n---\n\n{content.strip()}"


def build_skill_selection_messages(
    clipboard_text: str,
    spoken_prompt: str,
    skills: Sequence[AmendSkill],
) -> List[Dict[str, str]]:
    """Build the upfront skill-selection request containing only skill names and descriptions."""
    catalog_lines = [f"[{idx}] {skill.name}: {skill.description}" for idx, skill in enumerate(skills, start=1)]
    catalog = "\n".join(catalog_lines)
    user_content = (
        "--- AVAILABLE SKILLS ---\n"
        f"{catalog}\n"
        "--- END AVAILABLE SKILLS ---\n\n"
        "--- TEXT TO TRANSFORM (clipboard) ---\n"
        f"{clipboard_text}\n"
        "--- END TEXT ---\n\n"
        "--- USER PROMPT (spoken instructions) ---\n"
        f"{spoken_prompt}\n"
        "--- END USER PROMPT ---"
    )
    return [
        {"role": "system", "content": SKILL_SELECTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_selected_skill_indices(raw_response: str, max_index: int) -> List[int]:
    """Parse a JSON array of 1-based skill indices; returns [] on invalid output."""
    if not raw_response or max_index < 1:
        return []
    match = _JSON_ARRAY_RE.search(raw_response)
    if match is None:
        return []
    try:
        parsed = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    selected: List[int] = []
    seen: set[int] = set()
    for item in parsed:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            idx = item
        elif isinstance(item, str) and item.strip().isdigit():
            idx = int(item.strip())
        else:
            continue
        if 1 <= idx <= max_index and idx not in seen:
            seen.add(idx)
            selected.append(idx)
    return selected


def resolve_selected_skills(raw_response: str, skills: Sequence[AmendSkill]) -> List[AmendSkill]:
    """Map model-selected 1-based indices back to ``AmendSkill`` objects."""
    indices = parse_selected_skill_indices(raw_response, len(skills))
    return [skills[idx - 1] for idx in indices]


def format_skills_for_amend_system(selected_skills: Sequence[AmendSkill]) -> str:
    """Format full content of selected skills for injection into the Amend system prompt."""
    if not selected_skills:
        return ""
    blocks = [f"[Skill: {skill.name}]\n{skill.content.strip()}" for skill in selected_skills]
    return "### Active Skills\n\nFollow these skill instructions for this transformation:\n\n" + "\n\n".join(blocks)
