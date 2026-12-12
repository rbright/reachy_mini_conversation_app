"""Tests for persisted instance-local startup settings."""

import os

import pytest

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.startup_settings import (
    StartupSettings,
    read_startup_settings,
    write_startup_settings,
    load_startup_settings_into_runtime,
)


PROFILE_ENV = "REACHY_MINI_CUSTOM_PROFILE"


@pytest.fixture(autouse=True)
def restore_runtime_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the runtime profile and its environment variable, which loading sets."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", None)
    monkeypatch.setenv(PROFILE_ENV, "")


def test_write_and_read_startup_settings(tmp_path) -> None:
    """Startup settings should round-trip through startup_settings.json."""
    write_startup_settings(tmp_path, profile="sorry_bro", voice="shimmer")

    assert read_startup_settings(tmp_path) == StartupSettings(profile="sorry_bro", voice="shimmer")


def test_load_startup_settings_into_runtime_applies_profile_when_no_env(monkeypatch, tmp_path) -> None:
    """Startup settings should seed the runtime profile when no explicit env override exists."""
    write_startup_settings(tmp_path, profile="sorry_bro", voice="shimmer")
    monkeypatch.delenv(PROFILE_ENV)

    settings = load_startup_settings_into_runtime(tmp_path)

    assert settings == StartupSettings(profile="sorry_bro", voice="shimmer")
    assert config.REACHY_MINI_CUSTOM_PROFILE == "sorry_bro"
    assert os.environ[PROFILE_ENV] == "sorry_bro"


def test_load_startup_settings_into_runtime_saved_settings_override_env(monkeypatch, tmp_path) -> None:
    """Saved startup settings should override a profile env value from an instance or inherited `.env`."""
    write_startup_settings(tmp_path, profile="sorry_bro", voice="shimmer")
    monkeypatch.setenv(PROFILE_ENV, "env_profile")

    settings = load_startup_settings_into_runtime(tmp_path)

    assert settings == StartupSettings(profile="sorry_bro", voice="shimmer")
    assert config.REACHY_MINI_CUSTOM_PROFILE == "sorry_bro"
    assert os.environ[PROFILE_ENV] == "sorry_bro"


def test_load_startup_settings_into_runtime_preserves_inherited_env_without_saved_settings(
    monkeypatch, tmp_path
) -> None:
    """Inherited env config should still apply when no startup settings have been saved."""
    monkeypatch.setenv(PROFILE_ENV, "env_profile")

    settings = load_startup_settings_into_runtime(tmp_path)

    assert settings == StartupSettings()
    assert config.REACHY_MINI_CUSTOM_PROFILE is None
    assert os.environ[PROFILE_ENV] == "env_profile"
