"""Local model settings; neither credentials nor model names belong in a notebook."""
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / ".lecture-model.json"
FIELDS = {
    "mode": "LECTURE_MODE", "recording": "LECTURE_RECORDING",
    "api_url": "LECTURE_API_URL", "protocol": "LECTURE_API_PROTOCOL",
    "model_id": "LECTURE_MODEL_ID", "key_file": "LECTURE_API_KEY_FILE",
    "embedding_model_id": "LECTURE_EMBEDDING_MODEL_ID",
    "live_embeddings": "LECTURE_LIVE_EMBEDDINGS",
    "max_tokens": "LECTURE_MAX_TOKENS", "reasoning_effort": "LECTURE_REASONING_EFFORT",
    "json_mode": "LECTURE_JSON_MODE", "timeout_seconds": "LECTURE_API_TIMEOUT",
    "resume_recording": "LECTURE_RESUME_RECORDING",
    "replay_delay_seconds": "LECTURE_REPLAY_DELAY_SECONDS",
}


def model_settings():
    settings = {}
    recording_manifest = ROOT / "data" / "model_recording.json"
    if recording_manifest.is_file():
        try:
            recording = json.loads(recording_manifest.read_text())
            name = recording["recording"]
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name):
                raise ValueError
            settings.update({"LECTURE_MODE": "replay", "LECTURE_RECORDING": name,
                             "LECTURE_LIVE_EMBEDDINGS": "1" if recording.get("live_embeddings") else "0"})
        except (ValueError, KeyError, TypeError, OSError):
            raise ValueError('Check the model recording manifest.') from None
    if CONFIG_PATH.is_file():
        try:
            local = json.loads(CONFIG_PATH.read_text())
            if not isinstance(local, dict) or set(local) - set(FIELDS):
                raise ValueError
            for field, variable in FIELDS.items():
                if field in local:
                    value = local[field]
                    if not isinstance(value, (str, int, bool)):
                        raise ValueError
                    settings[variable] = str(int(value)) if isinstance(value, bool) else str(value)
        except (ValueError, OSError):
            raise ValueError('Check the local model settings file.') from None
    allowed = set(FIELDS.values()) | {"LECTURE_API_KEY", "LECTURE_LIVE"}
    settings.update({key: value for key, value in os.environ.items() if key in allowed})
    # An explicit legacy switch must also override the saved default mode.
    if "LECTURE_MODE" not in os.environ and os.environ.get("LECTURE_LIVE") == "1":
        settings["LECTURE_MODE"] = "live"
    return settings


def read_api_key(settings):
    if settings.get("LECTURE_API_KEY"):
        return settings["LECTURE_API_KEY"]
    if not settings.get("LECTURE_API_KEY_FILE"):
        return ""
    path = Path(settings["LECTURE_API_KEY_FILE"]).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    try:
        if path.stat().st_size > 65536:
            raise ValueError
        content = path.read_text().strip()
        tokens = set(re.findall(r"sk-or-v1-[A-Za-z0-9_-]{16,}", content))
        if len(tokens) != 1:
            raise ValueError
        return tokens.pop()
    except (OSError, ValueError, UnicodeError):
        raise ValueError('Could not read a single OpenRouter key from the selected file.') from None
