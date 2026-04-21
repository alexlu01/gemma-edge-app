import logging
import os
from pathlib import Path

from llama_cpp import Llama

logger = logging.getLogger(__name__)

_model: Llama | None = None

MODEL_LOCAL_PATH = "/tmp/gemma-4-e4b-it-Q4_K_M.gguf"
MODEL_VOLUME_PATH = os.environ.get(
    "MODEL_VOLUME_PATH",
    "/Volumes/<catalog>/<schema>/<volume>/gemma-4-e4b-it-Q4_K_M.gguf",
)
N_CTX = int(os.environ.get("N_CTX", "4096"))
N_THREADS = int(os.environ.get("N_THREADS", "4"))


def _download_from_volume(volume_path: str, dest: Path) -> None:
    """Download a file from a UC Volume via the Databricks SDK Files API."""
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    logger.info("Downloading model via SDK: %s -> %s", volume_path, dest)

    resp = w.files.download(volume_path)
    written = 0
    chunk_size = 8 * 1024 * 1024  # 8 MB
    with open(dest, "wb") as f:
        while True:
            chunk = resp.contents.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            written += len(chunk)
            if written % (256 * 1024 * 1024) == 0:  # log every 256 MB
                logger.info("Downloaded %.1f GB...", written / (1024**3))

    size_gb = dest.stat().st_size / (1024**3)
    logger.info("Download complete (%.2f GB)", size_gb)


def load_model() -> Llama:
    global _model
    if _model is not None:
        return _model

    local = Path(MODEL_LOCAL_PATH)

    # Remove corrupt/incomplete cached files (valid Q4_K_M is ~5 GB)
    MIN_SIZE = 1_000_000_000  # 1 GB
    if local.exists() and local.stat().st_size < MIN_SIZE:
        logger.warning("Cached file too small (%d bytes), removing", local.stat().st_size)
        local.unlink()

    # Download from UC Volume via SDK if not already cached locally
    if not local.exists() and MODEL_VOLUME_PATH:
        _download_from_volume(MODEL_VOLUME_PATH, local)

    if not local.exists():
        raise FileNotFoundError(
            f"Model not found at {local}. "
            "Set MODEL_VOLUME_PATH to your UC Volume GGUF path."
        )

    logger.info("Loading model from %s (ctx=%d, threads=%d)", local, N_CTX, N_THREADS)
    _model = Llama(
        model_path=str(local),
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_threads_batch=N_THREADS,
        use_mmap=True,
        use_mlock=False,
        n_gpu_layers=0,
        n_batch=256,
        type_k=1,   # FP16 KV-cache (Q4/Q8 requires flash_attn on CPU)
        type_v=1,   # FP16 KV-cache
        verbose=False,
    )
    logger.info("Model ready")
    return _model


def get_model() -> Llama:
    if _model is None:
        raise RuntimeError("Model not loaded")
    return _model
