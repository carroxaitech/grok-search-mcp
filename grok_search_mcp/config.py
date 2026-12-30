"""Unified single-file configuration management for grok-search-mcp."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ApiMode = Literal["auto", "responses", "chat"]

CONFIG_ENV_VAR = "GROK_SEARCH_MCP_CONFIG"
DEFAULT_CONFIG_PATH = Path.home() / ".grok_search_mcp" / "config.json"


def _parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in ("true", "1", "yes", "on"):
            return True
        if lower in ("false", "0", "no", "off"):
            return False
    return default


def _parse_int(value: Any, default: int, minimum: int | None = None) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None and parsed < minimum:
        return minimum
    return parsed


def _parse_float(value: Any, default: float, minimum: float | None = None) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None and parsed < minimum:
        return minimum
    return parsed


def _str_or_env(data: dict[str, Any], key: str, env_name: str, default: str = "") -> str:
    raw = data.get(key)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    env_val = os.getenv(env_name, "").strip()
    if env_val:
        return env_val
    return default


def _bool_or_env(data: dict[str, Any], key: str, env_name: str, default: bool) -> bool:
    if key in data and data[key] is not None:
        return _parse_bool(data[key], default)
    env_val = os.getenv(env_name)
    if env_val is not None and env_val.strip() != "":
        return _parse_bool(env_val, default)
    return default


def mask_secret(secret: str) -> str:
    """Mask an API key for safe display."""
    if not secret:
        return "未配置"
    if len(secret) <= 8:
        return "***"
    return f"{secret[:4]}{'*' * (len(secret) - 8)}{secret[-4:]}"


def apply_model_suffix(api_url: str, model: str) -> str:
    """Append ':online' for OpenRouter endpoints when not already present."""
    if "openrouter" in (api_url or "").lower() and ":online" not in model:
        return f"{model}:online"
    return model


@dataclass
class GrokConfig:
    api_url: str = ""
    api_key: str = ""
    model: str = "grok-search"
    api_mode: ApiMode = "auto"
    enable_web_search: bool = True
    enable_x_search: bool = True
    timeout_seconds: float = 120.0
    proxy: str = ""

    @property
    def effective_model(self) -> str:
        return apply_model_suffix(self.api_url, self.model)

    def validate(self) -> None:
        if not self.api_url:
            raise ValueError(
                "Grok API URL 未配置。请在 ~/.grok_search_mcp/config.json 中填写 grok.api_url 或设置 GROK_API_URL。"
            )
        if not self.api_key:
            raise ValueError(
                "Grok API Key 未配置。请在 ~/.grok_search_mcp/config.json 中填写 grok.api_key 或设置 GROK_API_KEY。"
            )


@dataclass
class TavilyConfig:
    enabled: bool = True
    api_url: str = "https://api.tavily.com"
    api_key: str = ""

    @property
    def is_available(self) -> bool:
        return self.enabled and bool(self.api_key)


@dataclass
class FirecrawlConfig:
    enabled: bool = True
    api_url: str = "https://api.firecrawl.dev/v2"
    api_key: str = ""

    @property
    def is_available(self) -> bool:
        return self.enabled and bool(self.api_key)


@dataclass
class RetryConfig:
    max_attempts: int = 3
    multiplier: float = 1.0
    max_wait: int = 10


@dataclass
class LoggingConfig:
    level: str = "INFO"
    debug: bool = False


@dataclass
class AppConfig:
    grok: GrokConfig = field(default_factory=GrokConfig)
    tavily: TavilyConfig = field(default_factory=TavilyConfig)
    firecrawl: FirecrawlConfig = field(default_factory=FirecrawlConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    config_path: Path = DEFAULT_CONFIG_PATH
    config_file_exists: bool = False

    def to_masked_dict(self) -> dict[str, Any]:
        status = "✅ 配置完整"
        try:
            self.grok.validate()
        except ValueError as exc:
            status = f"❌ 配置错误: {exc}"

        return {
            "config_path": str(self.config_path),
            "config_file_exists": self.config_file_exists,
            "config_status": status,
            "grok": {
                "api_url": self.grok.api_url or "未配置",
                "api_key": mask_secret(self.grok.api_key),
                "model": self.grok.model,
                "effective_model": self.grok.effective_model,
                "api_mode": self.grok.api_mode,
                "enable_web_search": self.grok.enable_web_search,
                "enable_x_search": self.grok.enable_x_search,
                "timeout_seconds": self.grok.timeout_seconds,
                "proxy": self.grok.proxy or "未配置",
            },
            "tavily": {
                "enabled": self.tavily.enabled,
                "api_url": self.tavily.api_url,
                "api_key": mask_secret(self.tavily.api_key),
                "available": self.tavily.is_available,
            },
            "firecrawl": {
                "enabled": self.firecrawl.enabled,
                "api_url": self.firecrawl.api_url,
                "api_key": mask_secret(self.firecrawl.api_key),
                "available": self.firecrawl.is_available,
            },
            "retry": {
                "max_attempts": self.retry.max_attempts,
                "multiplier": self.retry.multiplier,
                "max_wait": self.retry.max_wait,
            },
            "logging": {
                "level": self.logging.level,
                "debug": self.logging.debug,
            },
        }


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    if config_path is not None:
        return Path(config_path).expanduser()
    env_path = os.getenv(CONFIG_ENV_VAR, "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_CONFIG_PATH


def _read_raw_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load unified config fresh from disk with environment fallbacks."""
    path = resolve_config_path(config_path)
    exists = path.exists()
    raw = _read_raw_json(path)

    grok_raw = raw.get("grok") if isinstance(raw.get("grok"), dict) else {}
    tavily_raw = raw.get("tavily") if isinstance(raw.get("tavily"), dict) else {}
    firecrawl_raw = raw.get("firecrawl") if isinstance(raw.get("firecrawl"), dict) else {}
    retry_raw = raw.get("retry") if isinstance(raw.get("retry"), dict) else {}
    logging_raw = raw.get("logging") if isinstance(raw.get("logging"), dict) else {}

    mode_str = _str_or_env(grok_raw, "api_mode", "GROK_API_MODE", "auto").lower()
    api_mode: ApiMode = mode_str if mode_str in ("auto", "responses", "chat") else "auto"

    grok = GrokConfig(
        api_url=_str_or_env(grok_raw, "api_url", "GROK_API_URL", "").rstrip("/"),
        api_key=_str_or_env(grok_raw, "api_key", "GROK_API_KEY", ""),
        model=_str_or_env(grok_raw, "model", "GROK_MODEL", "grok-search"),
        api_mode=api_mode,
        enable_web_search=_bool_or_env(grok_raw, "enable_web_search", "GROK_ENABLE_WEB_SEARCH", True),
        enable_x_search=_bool_or_env(grok_raw, "enable_x_search", "GROK_ENABLE_X_SEARCH", True),
        timeout_seconds=_parse_float(
            grok_raw.get("timeout_seconds", os.getenv("GROK_TIMEOUT_SECONDS")),
            default=120.0,
            minimum=5.0,
        ),
        proxy=_str_or_env(grok_raw, "proxy", "GROK_PROXY", ""),
    )

    tavily = TavilyConfig(
        enabled=_bool_or_env(tavily_raw, "enabled", "TAVILY_ENABLED", True),
        api_url=_str_or_env(tavily_raw, "api_url", "TAVILY_API_URL", "https://api.tavily.com").rstrip("/"),
        api_key=_str_or_env(tavily_raw, "api_key", "TAVILY_API_KEY", ""),
    )

    firecrawl = FirecrawlConfig(
        enabled=_bool_or_env(firecrawl_raw, "enabled", "FIRECRAWL_ENABLED", True),
        api_url=_str_or_env(firecrawl_raw, "api_url", "FIRECRAWL_API_URL", "https://api.firecrawl.dev/v2").rstrip("/"),
        api_key=_str_or_env(firecrawl_raw, "api_key", "FIRECRAWL_API_KEY", ""),
    )

    retry = RetryConfig(
        max_attempts=_parse_int(
            retry_raw.get("max_attempts", os.getenv("GROK_RETRY_MAX_ATTEMPTS")),
            default=3,
            minimum=0,
        ),
        multiplier=_parse_float(
            retry_raw.get("multiplier", os.getenv("GROK_RETRY_MULTIPLIER")),
            default=1.0,
            minimum=0.1,
        ),
        max_wait=_parse_int(
            retry_raw.get("max_wait", os.getenv("GROK_RETRY_MAX_WAIT")),
            default=10,
            minimum=1,
        ),
    )

    logging_cfg = LoggingConfig(
        level=_str_or_env(logging_raw, "level", "GROK_LOG_LEVEL", "INFO").upper(),
        debug=_bool_or_env(logging_raw, "debug", "GROK_DEBUG", False),
    )

    return AppConfig(
        grok=grok,
        tavily=tavily,
        firecrawl=firecrawl,
        retry=retry,
        logging=logging_cfg,
        config_path=path,
        config_file_exists=exists,
    )


def save_model(model: str, config_path: str | Path | None = None) -> tuple[str, str, Path]:
    """Persist a new default model inside the unified config file."""
    cleaned = (model or "").strip()
    if not cleaned:
        raise ValueError("模型 ID 不能为空")

    path = resolve_config_path(config_path)
    current = load_config(path)
    previous_model = current.grok.model

    raw = _read_raw_json(path)
    grok_section = raw.get("grok") if isinstance(raw.get("grok"), dict) else {}
    grok_section["model"] = cleaned
    raw["grok"] = grok_section

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    updated = load_config(path)
    return previous_model, updated.grok.effective_model, path
