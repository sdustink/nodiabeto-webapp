"""Settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _path(env_name: str, default: Path) -> Path:
    value = os.getenv(env_name)
    path = Path(value) if value else default
    return path if path.is_absolute() else (BASE_DIR / path)


ON_VERCEL = bool(os.getenv("VERCEL"))

MODEL_PATH = _path("MODEL_PATH", BASE_DIR / "model" / "model.pkl")
# Di Vercel hanya /tmp yang bisa ditulis (data sementara).
DATABASE_PATH = _path(
    "DATABASE_PATH",
    Path("/tmp/nodiabeto.db") if ON_VERCEL else BASE_DIR / "data" / "nodiabeto.db",
)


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
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true" if ON_VERCEL else "false").lower() == "true"

# Share of diagnosed diabetes in the full BRFSS 2015 file, and in the 50/50 training file.
# Used to turn the model score into an approximate real-world probability.
REAL_PREVALENCE = 0.1393
TRAIN_PREVALENCE = 0.5

# A score (model probability x 100) is placed in the last band whose minScore it reaches.
# The cut-offs come from the notebook (section 13): the "uncertain" zone is 0.385 to 0.635
# and the accuracy-optimal cut-off is 0.51. The frontend prints whole numbers, so 38.5 and
# 63.5 are rounded up to 39 and 64.
#   Low        model is fairly sure: no diabetes
#   Moderate   uncertain zone, leaning no
#   High       uncertain zone, leaning yes (predicted positive)
#   Very high  model is fairly sure: diabetes
RISK_LEVELS = [
    {"name": "Low", "minScore": 0},
    {"name": "Moderate", "minScore": 39},
    {"name": "High", "minScore": 51},
    {"name": "Very high", "minScore": 64},
]
