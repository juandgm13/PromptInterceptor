"""
Configuration management for PromptInterceptor.
"""

import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator


class Config(BaseModel):
    """Configuration model for the proxy."""

    # Project metadata
    project_name: str = "PromptInterceptor"
    project_description: str = "PromptInterceptor - Ollama Traffic Interceptor for AI Clients"
    debug: bool = False
    debug_intercept: bool = False  # Enable detailed tracing of the intercept pipeline to stdout

    # Server configuration
    proxy_port: int = 8080
    proxy_host: str = "0.0.0.0"

    # Target Ollama server
    target: str = "http://localhost:11434"
    target_port: int = 11434

    # What runs at `target`: "ollama" (default) or "strata" (Strata's OpenAI/Anthropic-compatible
    # server, https://github.com/Niko1221/Strata). With "strata" the context size is fixed when the
    # model starts, so no num_ctx is injected, and the context is read from GET /v1/models.
    backend: str = "ollama"

    # API key of a Strata server started with --api-key (strata-launcher.bat -ApiKey). Used by the
    # launcher's Check and written into opencode.json, and by the proxy's own /v1/models lookups.
    # Never added to client requests: clients send their own Authorization header, which is forwarded.
    strata_api_key: str = ""

    # Proxy mode: "passthrough" or "intercept"
    mode: str = "passthrough"

    # Read timeout in seconds for forwarding requests to Ollama (0 = no limit; connect is always 10s)
    timeout: int = 300

    # Seconds to hold an intercepted request waiting for a dashboard decision before auto-forwarding
    intercept_timeout: float = 30.0

    # Timeout for health checks (shorter than proxy timeout)
    health_timeout: float = 5.0

    # Logging configuration
    log_dir: str = "logs"
    log_size_limit: int = 1024 * 1024  # 1MB per file
    max_log_files: int = 10

    # CORS settings
    allow_origins: List[str] = Field(default_factory=lambda: ["*"])
    allow_methods: List[str] = Field(default_factory=lambda: ["GET", "POST", "PUT", "DELETE", "OPTIONS"])
    allow_headers: List[str] = Field(default_factory=lambda: ["*"])

    # Rule configuration
    rules: List[Dict[str, Any]] = Field(default_factory=list)

    # Dashboard settings
    dashboard_enabled: bool = True
    dashboard_port: int = 9090

    # Request paths left out of the dashboard's Live Prompts table unless the viewer
    # ticks "Show model discovery". OpenCode 2.0+ polls these constantly to list models.
    # They are still proxied and logged to disk.
    dashboard_hidden_paths: List[str] = Field(default_factory=lambda: ["/api/tags", "/api/show", "/api/version"])

    # Context usage alert
    context_alert_enabled: bool = True
    context_alert_threshold: int = 80  # 0-100 percentage

    # Model names to watch for rules
    model_names: List[str] = Field(default_factory=lambda: ["llama3", "mistral"])

    # Context window injected as options.num_ctx (only when inject_context_size is True)
    context_size: int = 32768

    # Override the client's num_ctx with context_size. The launcher enables it only for
    # "Python App (Ollama)"; Only Proxy / Open Code / headless keep Ollama's default.
    inject_context_size: bool = False

    # Default model selected in the launcher
    default_model: str = ""

    # Launcher: working directory for Claude Code / Open Code
    client_work_dir: str = ""

    # Launcher: Python app entry point path
    python_app_path: str = ""

    # Launcher: command to launch the Python app (supports arguments)
    python_app_command: str = "python main.py"

    # Launcher: whether to activate a .venv before running the Python app
    python_app_use_venv: bool = False

    # Launcher: environment variable name the Python app uses to configure the Ollama host
    python_app_env_var: str = "OLLAMA_HOST"

    @field_validator("backend", mode="before")
    @classmethod
    def _normalise_backend(cls, value: Any) -> str:
        """Lower-case the backend; anything unknown falls back to "ollama" so an old config still loads."""
        text = str(value or "ollama").strip().lower()
        return text if text in ("ollama", "strata") else "ollama"


# Location of config.json. Read at call time so tests can point it elsewhere.
CONFIG_PATH = Path(__file__).parent / "config.json"


def load_config(path: Optional[Path] = None) -> Config:
    """Load configuration from JSON file."""
    config_path = path or CONFIG_PATH

    if not config_path.exists():
        return Config()

    try:
        with open(config_path) as f:
            data = json.load(f)
        return Config(**data)
    except (json.JSONDecodeError, KeyError, OSError, ValueError):
        return Config()


def save_config(config: Config) -> None:
    """Save configuration to JSON file.

    Raises:
        OSError: if the file cannot be written (e.g. permission denied).
    """
    config_path = CONFIG_PATH
    try:
        with open(config_path, "w") as f:
            json.dump(config.model_dump(), f, indent=2)
    except OSError as exc:
        raise OSError(f"Failed to save configuration to {config_path}: {exc}") from exc


def get_config() -> Config:
    """Get current configuration."""
    return load_config()


# Global config instance
_config = None


def get_global_config() -> Config:
    """Get global config instance (cached)."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def reload_config():
    """Reload configuration from disk."""
    global _config
    _config = load_config()


BACKENDS = ("ollama", "strata")

# Default target port per backend (Strata's own default is 8080, the proxy's port, so 8081 is used).
BACKEND_DEFAULT_PORTS = {"ollama": 11434, "strata": 8081}

BACKEND_LABELS = {"ollama": "Ollama", "strata": "Strata"}


def is_strata(config: Config) -> bool:
    """True when the target is a Strata server."""
    return (getattr(config, "backend", "ollama") or "ollama").lower() == "strata"


def backend_label(config: Config) -> str:
    """Human name of the configured backend, for messages ("Ollama" / "Strata")."""
    return BACKEND_LABELS.get((getattr(config, "backend", "ollama") or "ollama").lower(), "Ollama")


def strata_auth_headers(config: Config) -> Dict[str, str]:
    """Authorization header for the proxy's own requests to Strata ({} for Ollama or without a key)."""
    key = (getattr(config, "strata_api_key", "") or "").strip()
    if is_strata(config) and key:
        return {"Authorization": f"Bearer {key}"}
    return {}


def effective_context_size(config: Config) -> Optional[int]:
    """context_size when the num_ctx override is active, else None (Ollama's default applies).

    Always None for Strata: its context is set when the model starts and num_ctx means nothing to it.
    """
    if is_strata(config):
        return None
    if config.inject_context_size and config.context_size > 0:
        return config.context_size
    return None


def config_to_json(config: Config) -> dict:
    """Convert config to JSON-serializable dict."""
    return config.model_dump()
