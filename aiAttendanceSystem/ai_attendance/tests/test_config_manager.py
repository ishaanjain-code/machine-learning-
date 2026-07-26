"""
tests/test_config_manager.py
============================
Unit tests for src/core/config_manager.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core.config_manager import ConfigManager, _DEFAULTS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_manager(tmp_dir: Path, overrides: dict | None = None) -> ConfigManager:
    cfg_path = tmp_dir / "config.json"
    data = {**_DEFAULTS, **(overrides or {})}
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    return ConfigManager(config_path=cfg_path)


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

class TestInit:
    def test_defaults_written_when_file_missing(self, tmp_dir):
        cfg_path = tmp_dir / "new_config.json"
        assert not cfg_path.exists()
        mgr = ConfigManager(config_path=cfg_path)
        assert cfg_path.exists()
        assert mgr.get("start_time") == _DEFAULTS["start_time"]

    def test_loads_existing_file(self, tmp_dir):
        mgr = make_manager(tmp_dir, {"start_time": "09:30"})
        assert mgr.get("start_time") == "09:30"

    def test_unknown_keys_in_file_are_ignored(self, tmp_dir):
        cfg_path = tmp_dir / "config.json"
        cfg_path.write_text(
            json.dumps({**_DEFAULTS, "unknown_key": "value"}),
            encoding="utf-8",
        )
        mgr = ConfigManager(config_path=cfg_path)
        assert mgr.get("unknown_key") is None

    def test_corrupt_json_falls_back_to_defaults(self, tmp_dir):
        cfg_path = tmp_dir / "config.json"
        cfg_path.write_text("NOT_JSON{{{", encoding="utf-8")
        mgr = ConfigManager(config_path=cfg_path)
        assert mgr.get("start_time") == _DEFAULTS["start_time"]

    def test_missing_keys_filled_with_defaults(self, tmp_dir):
        cfg_path = tmp_dir / "config.json"
        # Only write a partial config
        cfg_path.write_text(json.dumps({"start_time": "07:00"}), encoding="utf-8")
        mgr = ConfigManager(config_path=cfg_path)
        assert mgr.get("start_time") == "07:00"
        assert mgr.get("end_time") == _DEFAULTS["end_time"]


# ---------------------------------------------------------------------------
# get / set
# ---------------------------------------------------------------------------

class TestGetSet:
    def test_get_returns_default_for_missing_key(self, tmp_dir):
        mgr = make_manager(tmp_dir)
        assert mgr.get("nonexistent", "fallback") == "fallback"

    def test_set_persists_value(self, tmp_dir):
        cfg_path = tmp_dir / "config.json"
        data = {**_DEFAULTS}
        cfg_path.write_text(json.dumps(data), encoding="utf-8")
        mgr = ConfigManager(config_path=cfg_path)
        mgr.set("start_time", "10:00")
        assert mgr.get("start_time") == "10:00"

        # Reload from disk and verify persistence
        mgr2 = ConfigManager(config_path=cfg_path)
        assert mgr2.get("start_time") == "10:00"

    def test_set_unknown_key_raises(self, tmp_dir):
        mgr = make_manager(tmp_dir)
        with pytest.raises(ValueError, match="Unknown config key"):
            mgr.set("nonexistent_key", "value")

    def test_get_all_returns_copy(self, tmp_dir):
        mgr = make_manager(tmp_dir)
        all_cfg = mgr.get_all()
        all_cfg["start_time"] = "MUTATED"
        assert mgr.get("start_time") != "MUTATED"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:
    @pytest.mark.parametrize("key,bad_value", [
        ("start_time",  "25:00"),
        ("start_time",  "8:00"),      # missing leading zero
        ("end_time",    "17:99"),
        ("recognition_tolerance", 0.0),   # must be > 0
        ("recognition_tolerance", 1.5),   # must be ≤ 1
        ("detection_confidence",  -0.1),
        ("cooldown_seconds", 0),
        ("frame_width",  -1),
        ("frame_height",  0),
    ])
    def test_invalid_values_raise(self, tmp_dir, key, bad_value):
        mgr = make_manager(tmp_dir)
        with pytest.raises(ValueError):
            mgr.set(key, bad_value)

    @pytest.mark.parametrize("key,good_value", [
        ("start_time",  "00:00"),
        ("start_time",  "23:59"),
        ("recognition_tolerance", 0.01),
        ("recognition_tolerance", 1.0),
        ("cooldown_seconds", 1),
        ("frame_width",  640),
        ("frame_height", 480),
    ])
    def test_valid_values_accepted(self, tmp_dir, key, good_value):
        mgr = make_manager(tmp_dir)
        mgr.set(key, good_value)   # should not raise
        assert mgr.get(key) == good_value


# ---------------------------------------------------------------------------
# Password
# ---------------------------------------------------------------------------

class TestPassword:
    def test_no_password_by_default(self, tmp_dir):
        mgr = make_manager(tmp_dir)
        assert not mgr.is_password_set()

    def test_set_and_verify_password(self, tmp_dir):
        mgr = make_manager(tmp_dir)
        mgr.set_password("s3cr3t!")
        assert mgr.is_password_set()
        assert mgr.verify_password("s3cr3t!")
        assert not mgr.verify_password("wrong")

    def test_empty_password_raises(self, tmp_dir):
        mgr = make_manager(tmp_dir)
        with pytest.raises(ValueError):
            mgr.set_password("")

    def test_verify_without_password_returns_false(self, tmp_dir):
        mgr = make_manager(tmp_dir)
        assert not mgr.verify_password("anything")

    def test_password_hash_not_plaintext(self, tmp_dir):
        cfg_path = tmp_dir / "config.json"
        cfg_path.write_text(json.dumps(_DEFAULTS), encoding="utf-8")
        mgr = ConfigManager(config_path=cfg_path)
        mgr.set_password("mysecret")
        on_disk = json.loads(cfg_path.read_text())
        assert on_disk["password_hash"] != "mysecret"
        assert on_disk["password_hash"].startswith("$2b$")

    def test_password_survives_reload(self, tmp_dir):
        cfg_path = tmp_dir / "config.json"
        cfg_path.write_text(json.dumps(_DEFAULTS), encoding="utf-8")
        mgr1 = ConfigManager(config_path=cfg_path)
        mgr1.set_password("reload_test")

        mgr2 = ConfigManager(config_path=cfg_path)
        assert mgr2.verify_password("reload_test")
        assert not mgr2.verify_password("wrong")
