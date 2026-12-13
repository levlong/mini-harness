import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


@dataclass(frozen=True)
class Provider:
    name: str
    api_key: str
    base_url: str
    model: str


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    max_steps: int
    loop_limit: int
    workspace: Path
    keep_tool_results: int = 4
    max_retries: int = 5
    fallbacks: list[Provider] = field(default_factory=list)
    mcp_config: Path | None = None
    hooks_config: Path | None = None
    instructions_file: str = "HARNESS.md"
    permissions_config: Path | None = None

    @property
    def providers(self) -> list[Provider]:
        return [Provider("primary", self.api_key, self.base_url, self.model), *self.fallbacks]


def load_settings() -> Settings:
    api_key = os.getenv("GEMINI_API_KEY", "")
    model = os.getenv("MODEL", "")
    if not api_key or not model:
        raise SystemExit("Set GEMINI_API_KEY and MODEL in .env (see .env.example)")

    fallbacks = []
    if os.getenv("FALLBACK_API_KEY"):
        fb_url, fb_model = os.getenv("FALLBACK_BASE_URL", ""), os.getenv("FALLBACK_MODEL", "")
        if not fb_url or not fb_model:
            raise SystemExit("FALLBACK_API_KEY is set: also set FALLBACK_BASE_URL and FALLBACK_MODEL")
        fallbacks.append(Provider("fallback", os.environ["FALLBACK_API_KEY"], fb_url, fb_model))

    mcp = Path(os.getenv("MCP_CONFIG", "mcp.json"))
    hooks = Path(os.getenv("HOOKS_CONFIG", "hooks.json"))
    permissions = Path(os.getenv("PERMISSIONS_CONFIG", "permissions.json"))
    return Settings(
        api_key=api_key,
        base_url=os.getenv("BASE_URL", GEMINI_URL),
        model=model,
        max_steps=int(os.getenv("MAX_STEPS", "15")),
        loop_limit=int(os.getenv("LOOP_LIMIT", "3")),
        workspace=Path(os.getenv("WORKSPACE", ".")).resolve(),
        keep_tool_results=int(os.getenv("KEEP_TOOL_RESULTS", "4")),
        # With a fallback, give up on a rate-limited provider sooner (1+2s, not 1+2+4+8+16s)
        max_retries=int(os.getenv("MAX_RETRIES", "2" if fallbacks else "5")),
        fallbacks=fallbacks,
        mcp_config=mcp if mcp.exists() else None,
        hooks_config=hooks if hooks.exists() else None,
        instructions_file=os.getenv("INSTRUCTIONS_FILE", "HARNESS.md"),
        permissions_config=permissions if permissions.exists() else None,  # None = ask about everything
    )


def build_llm(s: Settings):
    from llm import LLM, FailoverLLM

    llms = [LLM(p.api_key, p.base_url, p.model, s.max_retries, name=f"{p.name}:{p.model}") for p in s.providers]
    return llms[0] if len(llms) == 1 else FailoverLLM(llms)
