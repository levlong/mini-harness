"""load_skill: fetch the full text of a skill listed in the system prompt."""

from pydantic import BaseModel, Field


class SkillArgs(BaseModel):
    name: str = Field(description="Skill name exactly as listed in the system prompt")


def register(reg, skills: dict):
    @reg.register("load_skill", "Load the full instructions of a skill", SkillArgs)
    def load_skill(name: str) -> str:
        if name not in skills:
            return f"ERROR: unknown skill '{name}'. Available: {', '.join(skills)}"
        return skills[name].body
