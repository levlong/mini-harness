"""Instruction loading: build the system prompt from files.

    prompts/system.md                      how the harness itself should behave
    + <parent dirs>/HARNESS.md             broad rules first
    + <workspace>/HARNESS.md               most specific last
    + one line per skill (name: description)
    = system prompt, sent with EVERY model call

Skills (`.harness/skills/<name>/SKILL.md`) are loaded in two stages: only the
description is always in the prompt; the body is fetched with the `load_skill`
tool when a task needs it. Long instructions then cost tokens only when used.

The file is HARNESS.md rather than CLAUDE.md on purpose: parent folders are read
too, and a CLAUDE.md found there (work, personal) would be sent to the provider.
"""

from dataclasses import dataclass, field
from pathlib import Path

BASE_PROMPT = (Path(__file__).parent / "prompts" / "system.md").read_text(encoding="utf-8").strip()
SKILLS_DIR = Path(".harness") / "skills"


@dataclass
class Skill:
    name: str
    description: str
    body: str


@dataclass
class Instructions:
    prompt: str = BASE_PROMPT
    files: list[Path] = field(default_factory=list)
    skills: dict[str, Skill] = field(default_factory=dict)


def find_files(workspace: Path, filename: str) -> list[Path]:
    """`filename` in the workspace and every parent, outermost first."""
    if not filename:
        return []
    dirs = [workspace, *workspace.parents]
    return [d / filename for d in reversed(dirs) if (d / filename).is_file()]


def parse_skill(path: Path) -> Skill:
    """SKILL.md = `key: value` lines between two `---` lines, then the body."""
    meta, body = {}, path.read_text(encoding="utf-8")
    parts = body.split("---\n", 2)
    if len(parts) == 3 and not parts[0].strip():
        meta = dict(line.split(":", 1) for line in parts[1].splitlines() if ":" in line)
        meta = {k.strip(): v.strip() for k, v in meta.items()}
        body = parts[2]
    name = meta.get("name") or path.parent.name
    return Skill(name, meta.get("description", "(no description)"), body.strip())


def load_instructions(workspace: Path, filename: str = "HARNESS.md") -> Instructions:
    sections = [BASE_PROMPT]
    files = find_files(workspace, filename)
    for f in files:
        text = f.read_text(encoding="utf-8").strip()
        sections.append(f"# Instructions from {f.name} ({_where(f, workspace)})\n\n{text}")

    skills = {}
    for path in sorted((workspace / SKILLS_DIR).glob("*/SKILL.md")):
        skill = parse_skill(path)
        skills[skill.name] = skill
    if skills:
        lines = "\n".join(f"- {s.name}: {s.description}" for s in skills.values())
        sections.append(
            "# Skills\n\nWhen a task matches a skill below, call load_skill first and "
            f"follow what it returns.\n\n{lines}"
        )
    return Instructions("\n\n".join(sections), files, skills)


def _where(f: Path, workspace: Path) -> str:
    # not the absolute path: the model doesn't need it and it contains the user name
    depth = len(workspace.parts) - len(f.parent.parts)
    return "workspace" if depth == 0 else f"{depth} folder(s) above the workspace"
