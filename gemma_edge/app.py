import logging
import os
import signal
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from gemma_edge.model import load_model
from gemma_edge.routers import chat

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "ui" / "dist"


def _handle_sigterm(*_):
    logger.info("SIGTERM received — shutting down")
    sys.exit(0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    signal.signal(signal.SIGTERM, _handle_sigterm)
    mlflow.set_tracking_uri("databricks")
    exp_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "/Shared/gemma-edge")
    artifact_location = os.environ.get("MLFLOW_ARTIFACT_LOCATION", "")
    if mlflow.get_experiment_by_name(exp_name) is None:
        kwargs = {"name": exp_name}
        if artifact_location:
            kwargs["artifact_location"] = artifact_location
        mlflow.create_experiment(**kwargs)
        logger.info("Created MLflow experiment %s (artifact_location=%s)", exp_name, artifact_location or "default")
    mlflow.set_experiment(exp_name)
    logger.info("MLflow experiment configured")
    logger.info("Loading model...")
    load_model()
    yield
    logger.info("Shutdown complete")


app = FastAPI(title="Gemma Edge", lifespan=lifespan)
app.include_router(chat.router, prefix="/api")


@app.get("/health")
async def health():
    return {"status": "ok", "model": "gemma-4-e4b"}


# --- Serve frontend static build ---
if FRONTEND_DIR.exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIR / "assets")),
        name="assets",
    )

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        # Resolve within the build dir and reject anything that escapes it, so a
        # crafted path (e.g. ../../../etc/passwd, or an encoded %2e%2e traversal)
        # can't be used to read arbitrary files off the app container.
        base = FRONTEND_DIR.resolve()
        candidate = (base / full_path).resolve()
        if candidate.is_file() and candidate.is_relative_to(base):
            return FileResponse(str(candidate))
        return FileResponse(str(base / "index.html"))
