"""Settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _path(env_name: str, default: Path) -> Path:
    value = os.getenv(env_name)
    path = Path(value) if value else default
    return path if path.is_absolute() else (BASE_DIR / path)


MODEL_PATH = _path("MODEL_PATH", BASE_DIR / "model" / "model.pkl")
DATABASE_PATH = _path("DATABASE_PATH", BASE_DIR / "data" / "nodiabeto.db")


def _default_frontend() -> Path:
    # In the repo the frontend sits next to this backend folder (../frontend);
    # a copy placed inside this folder (./frontend) is used first if present.
    for candidate in (BASE_DIR / "frontend", BASE_DIR.parent / "frontend"):
        if candidate.is_dir():
            return candidate
    return BASE_DIR / "frontend"


FRONTEND_DIR = _path("FRONTEND_DIR", _default_frontend())

SESSION_COOKIE = "session"
SESSION_DAYS = int(os.getenv("SESSION_DAYS", "7"))
# Set COOKIE_SECURE=true when the site is served over HTTPS (any real deployment).
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"

# A score is placed in the last band whose minScore it reaches.
# The model is trained on a 50/50 sample, so 50 is its decision boundary.
# On the held-out test set the real diabetes rate in these bands was about
# 13% (<30), 42% (30-49), 61% (50-69) and 81% (70+).
RISK_LEVELS = [
    {"name": "Low", "minScore": 0},
    {"name": "Moderate", "minScore": 30},
    {"name": "High", "minScore": 50},
    {"name": "Very high", "minScore": 70},
]
