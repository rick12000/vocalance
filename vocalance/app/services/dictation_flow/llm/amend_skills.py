from __future__ import annotations

import json
import re
from typing import Dict, List, Sequence

from pydantic import BaseModel, ConfigDict

SKILL_SELECTION_SYSTEM_PROMPT = (
    "You select which optional skills apply to an amend request. "
    "Read the available skill descriptions, the TEXT TO TRANSFORM, and the USER PROMPT. "
    "Reply with ONLY a JSON array of 1-based integer skill numbers to apply (for example [1, 3]). "
    "If no skills apply, reply with []."
)

_JSON_ARRAY_RE = re.compile(r"\[[^\]]*\]")


class AmendSkill(BaseModel):
    """Immutable skill snapshot passed into a single Amend request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    description: str
    content: str


def build_skill_selection_messages(
    clipboard_text: str,
    spoken_prompt: str,
    skills: Sequence[AmendSkill],
) -> List[Dict[str, str]]:
    """Build the upfront skill-selection request containing only skill descriptions."""
    catalog_lines = [f"[{idx}] {skill.description}" for idx, skill in enumerate(skills, start=1)]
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
    blocks = [f"[Skill {idx}]\n{skill.content.strip()}" for idx, skill in enumerate(selected_skills, start=1)]
    return "### Active Skills\n\nFollow these skill instructions for this transformation:\n\n" + "\n\n".join(blocks)
