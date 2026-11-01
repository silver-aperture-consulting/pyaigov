"""Tests for pyaigov configuration."""

import pytest

from pyaigov.config import GovernanceConfig
from pyaigov.exceptions import ConfigError


def test_config_defaults():
    cfg = GovernanceConfig()
    assert cfg.strict_mode is False
    assert cfg.default_threshold == 0.8


def test_config_default_log_level():
    cfg = GovernanceConfig()
    assert cfg.log_level == "INFO"


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("PYAIGOV_STRICT", "true")
    cfg = GovernanceConfig.from_env()
    assert cfg.strict_mode is True


def test_config_from_env_threshold(monkeypatch):
    monkeypatch.setenv("PYAIGOV_THRESHOLD", "0.95")
    cfg = GovernanceConfig.from_env()
    assert cfg.default_threshold == 0.95


def test_config_from_env_log_level(monkeypatch):
    monkeypatch.setenv("PYAIGOV_LOG_LEVEL", "DEBUG")
    cfg = GovernanceConfig.from_env()
    assert cfg.log_level == "DEBUG"


def test_config_from_env_defaults(monkeypatch):
    monkeypatch.delenv("PYAIGOV_STRICT", raising=False)
    monkeypatch.delenv("PYAIGOV_THRESHOLD", raising=False)
    monkeypatch.delenv("PYAIGOV_LOG_LEVEL", raising=False)
    cfg = GovernanceConfig.from_env()
    assert cfg.strict_mode is False
    assert cfg.default_threshold == 0.8
    assert cfg.log_level == "INFO"


def test_config_from_env_invalid_threshold(monkeypatch):
    monkeypatch.setenv("PYAIGOV_THRESHOLD", "not_a_float")
    with pytest.raises(ConfigError):
        GovernanceConfig.from_env()


def test_config_strict_false(monkeypatch):
    monkeypatch.setenv("PYAIGOV_STRICT", "false")
    cfg = GovernanceConfig.from_env()
    assert cfg.strict_mode is False


def test_config_strict_1(monkeypatch):
    monkeypatch.setenv("PYAIGOV_STRICT", "1")
    cfg = GovernanceConfig.from_env()
    assert cfg.strict_mode is True
