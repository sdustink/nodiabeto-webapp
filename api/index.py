"""Pintu masuk Vercel: memuat FastAPI dari folder backend."""
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "backend"))

# Di Vercel hanya /tmp yang bisa ditulis, dan semua request lewat HTTPS.
os.environ.setdefault("DATABASE_PATH", "/tmp/nodiabeto.db")
os.environ.setdefault("COOKIE_SECURE", "true")

from app.database import init_db  # noqa: E402
from app.main import app  # noqa: E402,F401

init_db()
