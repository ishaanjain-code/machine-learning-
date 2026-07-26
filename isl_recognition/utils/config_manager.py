"""Configuration manager for ISL Recognition System.

Handles loading, saving, and validating application configuration,
including PIN hashing and verification.
"""

import hashlib
import json
import os
from typing import Any, Dict, Optional


DEFAULT_CONFIG = {
    "start_hour": 18,
    "end_hour": 22,
    "pin_hash": "8d969eef6ecad3c29a3a629280e686cf0c3f5d5a86aff3ca12020c923adc6c92",
}


class ConfigManager:
    """Manages application configuration with secure PIN storage.

    Handles reading/writing config.json, PIN hashing via SHA-256,
    and provides default values when config is missing or corrupted.
    """

    def __init__(self, config_path: str = "config.json") -> None:
        """Initialize ConfigManager with path to config file.

        Args:
            config_path: Path to the JSON configuration file.
        """
        self.config_path = config_path
        self._config: Dict[str, Any] = {}

    def load_config(self) -> Dict[str, Any]:
        """Load configuration from disk, returning defaults on failure.

        Returns:
            Dictionary containing configuration values.
        """
        if not os.path.exists(self.config_path):
            self._config = dict(DEFAULT_CONFIG)
            self.save_config(self._config)
            return self._config

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Fill in any missing keys with defaults
            for key, value in DEFAULT_CONFIG.items():
                if key not in data:
                    data[key] = value
            self._config = data
            return self._config
        except (json.JSONDecodeError, OSError, ValueError):
            self._config = dict(DEFAULT_CONFIG)
            return self._config

    def save_config(self, config: Dict[str, Any]) -> bool:
        """Save configuration dictionary to disk.

        Args:
            config: Dictionary of configuration values to persist.

        Returns:
            True if saved successfully, False otherwise.
        """
        try:
            config_dir = os.path.dirname(self.config_path)
            if config_dir and not os.path.exists(config_dir):
                os.makedirs(config_dir, exist_ok=True)
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=4)
            self._config = config
            return True
        except OSError:
            return False

    def get(self, key: str, default: Optional[Any] = None) -> Any:
        """Retrieve a configuration value by key.

        Args:
            key: Configuration key to look up.
            default: Value to return if key is not found.

        Returns:
            Configuration value or default.
        """
        if not self._config:
            self.load_config()
        return self._config.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Set a configuration value and persist to disk.

        Args:
            key: Configuration key.
            value: Value to store.
        """
        if not self._config:
            self.load_config()
        self._config[key] = value
        self.save_config(self._config)

    @staticmethod
    def hash_pin(pin: str) -> str:
        """Hash a PIN string using SHA-256.

        Args:
            pin: Plain-text PIN to hash.

        Returns:
            Hexadecimal SHA-256 hash string (64 characters).
        """
        return hashlib.sha256(pin.encode("utf-8")).hexdigest()

    @staticmethod
    def verify_pin(pin: str, pin_hash: str) -> bool:
        """Verify a PIN against its stored SHA-256 hash.

        Args:
            pin: Plain-text PIN to verify.
            pin_hash: Stored SHA-256 hash to compare against.

        Returns:
            True if PIN matches the hash, False otherwise.
        """
        return hashlib.sha256(pin.encode("utf-8")).hexdigest() == pin_hash
