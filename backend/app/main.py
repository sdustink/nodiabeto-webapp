"""NoDiabeto backend: the API under /api, and the frontend files on the same address.

Run from the repository root:
    uvicorn app.main:app --reload
"""
import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .database import init_db
from .errors import ApiError
from .ml_service import get_model
from .routers import auth, dashboard, predictions

logger = logging.getLogger("nodiabeto")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    get_model()   # load model.pkl now, so a missing or wrong file fails at startup
    yield


app = FastAPI(title="NoDiabeto API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


api = APIRouter(prefix="/api")
api.include_router(auth.router)
api.include_router(predictions.router)
api.include_router(dashboard.router)


@api.get("/health", tags=["system"])
def health():
    return {"status": "ok", "model": get_model().metrics.get("model")}


app.include_router(api)

# The frontend is served last so it can never shadow an /api route.
if config.FRONTEND_DIR.is_dir():
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/login.html")

    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
else:
    logger.warning("Frontend folder not found at %s. Only the API is available.", config.FRONTEND_DIR)

    @app.get("/", include_in_schema=False)
    def root_without_frontend():
        return {"message": "NoDiabeto API is running. Put the frontend files in the 'frontend' folder.",
                "docs": "/docs"}
