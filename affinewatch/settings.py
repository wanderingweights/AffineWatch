"""The one config file (``config.toml``, copied from ``config.example.toml``), loaded into Pydantic models.

Where it is read from: env ``AFFINEWATCH_CONFIG``, else ``config.toml`` at the repo root. A missing file gives the
defaults (LLM judges off), so the data pipeline and the site never need it. Unknown keys are an error, so a typo is
caught at setup time rather than silently ignored.

The API key is never printed: ``LlmSettings.api_key`` is a ``SecretStr``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from . import config

PASSWORD_PLACEHOLDER = "change-me-to-a-long-password"
PASSWORD_MIN = 12
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class SiteSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    domain: str = ""  # empty: setup.sh uses <public-ip-with-dashes>.sslip.io
    username: str = "admin"
    password: SecretStr = SecretStr("")

    @field_validator("domain")
    @classmethod
    def _domain(cls, v: str) -> str:
        v = v.strip().lower().removeprefix("https://").removeprefix("http://").rstrip("/")
        if v and not re.fullmatch(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?", v):
            raise ValueError(f"not a host name: {v!r}")
        return v

    @field_validator("username")
    @classmethod
    def _username(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", v):
            raise ValueError("letters, digits, '_', '.' or '-' only (1-64 characters)")
        return v

    def password_problem(self) -> str | None:
        """Why the password cannot be used, or None."""
        pw = self.password.get_secret_value()
        if pw == PASSWORD_PLACEHOLDER:
            return "site.password is still the placeholder from config.example.toml"
        if len(pw) < PASSWORD_MIN:
            return f"site.password must be at least {PASSWORD_MIN} characters"
        return None


class LlmSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    base_url: str = DEFAULT_BASE_URL  # any OpenAI-compatible chat completions endpoint
    api_key: SecretStr = SecretStr("")
    model: str = ""  # used for every role below that is not set
    # Per-role overrides. Judge A rules on everything; judge B re-checks what A flags; judge C is asked when A and B
    # agree an answer key is wrong on a question the model often answers with that key. The fallback / alt models are
    # only used when set. The classifier does the cheap, high-volume passes: topic tags, failure causes, the pool
    # screen, the answer-guess check, pull request labels and translating non-English replies.
    judge_a: str | None = None
    judge_b: str | None = None
    judge_b_fallback: str | None = None
    judge_c: str | None = None
    judge_c_alt: str | None = None
    classifier: str | None = None
    daily_budget_usd: float = Field(default=2.0, ge=0)
    # USD per million tokens, for models whose price the endpoint does not report (anything not on OpenRouter's
    # public model list). Used to reserve budget before a call and, when the reply carries no cost, to count it.
    # Unset: a deliberately high price (10 / 40) is assumed, so the cap still holds but spend is over-counted.
    price_prompt_per_mtok: float | None = Field(default=None, ge=0)
    price_completion_per_mtok: float | None = Field(default=None, ge=0)
    reasoning_effort: Literal["low", "medium", "high", "none"] = "medium"
    concurrency: int = Field(default=4, ge=1, le=32)

    @field_validator("base_url")
    @classmethod
    def _base_url(cls, v: str) -> str:
        v = v.strip().rstrip("/")
        if not re.match(r"https?://", v):
            raise ValueError("must start with http:// or https://")
        return v

    def role(self, name: str) -> str:
        """The model for a role: its override, else ``model``."""
        return (getattr(self, name) or "").strip() or self.model.strip()

    def optional_role(self, name: str) -> str | None:
        return (getattr(self, name) or "").strip() or None

    @property
    def is_openrouter(self) -> bool:
        return "openrouter.ai" in self.base_url

    def problems(self) -> list[str]:
        """What stops the judges from running (empty when they can)."""
        out = []
        if not self.model.strip() and not all(self.role(r) for r in ("judge_a", "judge_b", "judge_c", "classifier")):
            out.append("llm.model is empty (set it, or set every role: judge_a, judge_b, judge_c, classifier)")
        if not self.api_key.get_secret_value().strip():
            out.append("llm.api_key is empty")
        return out


class ScheduleSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    poll: bool = True  # check affine.io every poll_minutes and run at once when a round closes
    poll_minutes: int = Field(default=2, ge=1, le=60)
    refresh_minutes: int = Field(default=30, ge=5, le=1440)  # the full refresh, whatever the poll saw
    nightly: str = "04:20"  # local time of the nightly run that also reads the latest rounds' transcripts
    judge: str = "05:00"  # local time of the daily judging run (only when llm.enabled)

    @field_validator("nightly", "judge")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        m = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", v.strip())
        if not m:
            raise ValueError("use HH:MM (24-hour)")
        return f"{int(m.group(1)):02d}:{m.group(2)}"


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    site: SiteSettings = Field(default_factory=SiteSettings)
    llm: LlmSettings = Field(default_factory=LlmSettings)
    schedule: ScheduleSettings = Field(default_factory=ScheduleSettings)


class SettingsError(RuntimeError):
    pass


def config_path() -> Path:
    env = os.environ.get("AFFINEWATCH_CONFIG", "").strip()
    return Path(env).expanduser() if env else config.ROOT / "config.toml"


def load(path: Path | None = None) -> Settings:
    """The settings, or the defaults when the file does not exist. Raises SettingsError on a bad file."""
    p = path or config_path()
    if not p.exists():
        return Settings()
    try:
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SettingsError(f"{p}: {exc}") from None
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        lines = [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise SettingsError(f"{p}:\n  " + "\n  ".join(lines)) from None


def shell_exports(s: Settings) -> str:
    """The values setup.sh needs, as shell assignments (secrets left out)."""
    vals = {
        "AW_DOMAIN": s.site.domain,
        "AW_USERNAME": s.site.username,
        "AW_PASSWORD_PROBLEM": s.site.password_problem() or "",
        "AW_LLM_ENABLED": "1" if s.llm.enabled else "0",
        "AW_LLM_PROBLEMS": "; ".join(s.llm.problems()) if s.llm.enabled else "",
        "AW_POLL": "1" if s.schedule.poll else "0",
        "AW_POLL_MINUTES": str(s.schedule.poll_minutes),
        "AW_REFRESH_MINUTES": str(s.schedule.refresh_minutes),
        "AW_NIGHTLY": s.schedule.nightly,
        "AW_JUDGE_TIME": s.schedule.judge,
    }
    return "".join(f"{k}={shlex.quote(v)}\n" for k, v in vals.items())


def llm_toml(s: Settings) -> str:
    """The [llm] section alone, key included, as TOML: what the judging container is given (setup.sh writes it to a
    mode-600 file), so the site password never reaches a container."""
    lines = ["[llm]"]
    for k, v in s.llm.model_dump().items():
        if isinstance(v, SecretStr):
            v = v.get_secret_value()
        if v is None:
            continue
        if isinstance(v, bool):
            lines.append(f"{k} = {'true' if v else 'false'}")
        elif isinstance(v, (int, float)):
            lines.append(f"{k} = {v!r}")
        else:
            lines.append(f"{k} = {json.dumps(str(v), ensure_ascii=False)}")
    return "\n".join(lines) + "\n"
