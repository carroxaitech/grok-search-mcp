"""Unit tests for unified configuration loading and persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from grok_search_mcp.config import (
    CONFIG_ENV_VAR,
    apply_model_suffix,
    load_config,
    mask_secret,
    save_model,
)


def test_load_unified_config_from_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "grok": {
                    "api_url": "https://example.com/v1/",
                    "api_key": "sk-1234567890abcdef",
                    "model": "grok-4.7-build-fast",
                    "api_mode": "responses",
                    "enable_web_search": True,
                    "enable_x_search": False,
                    "timeout_seconds": 90,
                    "proxy": "http://127.0.0.1:10808",
                },
                "tavily": {"enabled": True, "api_key": "tvly-abcdef123456"},
                "firecrawl": {"enabled": False, "api_key": "fc-abcdef123456"},
                "retry": {"max_attempts": 2, "multiplier": 0.5, "max_wait": 5},
                "logging": {"level": "debug", "debug": True},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(CONFIG_ENV_VAR, str(cfg_file))

    cfg = load_config()
    assert cfg.config_file_exists is True
    assert cfg.grok.api_url == "https://example.com/v1"
    assert cfg.grok.model == "grok-4.7-build-fast"
    assert cfg.grok.api_mode == "responses"
    assert cfg.grok.enable_web_search is True
    assert cfg.grok.enable_x_search is False
    assert cfg.grok.timeout_seconds == 90.0
    assert cfg.grok.proxy == "http://127.0.0.1:10808"
    assert cfg.tavily.is_available is True
    assert cfg.firecrawl.is_available is False
    assert cfg.retry.max_attempts == 2
    assert cfg.logging.level == "DEBUG"
    assert cfg.logging.debug is True

    masked = cfg.to_masked_dict()
    assert masked["grok"]["api_key"].startswith("sk-1")
    assert masked["grok"]["api_key"].endswith("cdef")
    assert "567890ab" not in masked["grok"]["api_key"]
    assert masked["config_status"] == "✅ 配置完整"


def test_env_fallback_when_file_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "missing.json"
    monkeypatch.setenv(CONFIG_ENV_VAR, str(missing))
    monkeypatch.setenv("GROK_API_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("GROK_API_KEY", "sk-or-v1-testkey1234")
    monkeypatch.setenv("GROK_MODEL", "x-ai/grok-4")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-env-key")

    cfg = load_config()
    assert cfg.config_file_exists is False
    assert cfg.grok.api_url == "https://openrouter.ai/api/v1"
    assert cfg.grok.effective_model == "x-ai/grok-4:online"
    assert cfg.tavily.is_available is True


def test_save_model_preserves_other_sections(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "grok": {
                    "api_url": "https://api.x.ai/v1",
                    "api_key": "sk-test-12345678",
                    "model": "grok-search",
                },
                "tavily": {"api_key": "tvly-keep-me"},
            }
        ),
        encoding="utf-8",
    )

    prev, curr, saved_path = save_model("grok-4.7", config_path=cfg_file)
    assert prev == "grok-search"
    assert curr == "grok-4.7"
    assert saved_path == cfg_file

    reloaded = load_config(cfg_file)
    assert reloaded.grok.model == "grok-4.7"
    assert reloaded.tavily.api_key == "tvly-keep-me"


def test_helpers() -> None:
    assert mask_secret("") == "未配置"
    assert mask_secret("short") == "***"
    assert mask_secret("sk-1234567890") == "sk-1*****7890"
    assert apply_model_suffix("https://openrouter.ai/api/v1", "x-ai/grok-4") == "x-ai/grok-4:online"
    assert apply_model_suffix("https://openrouter.ai/api/v1", "x-ai/grok-4:online") == "x-ai/grok-4:online"
    assert apply_model_suffix("https://api.x.ai/v1", "grok-4.7") == "grok-4.7"
