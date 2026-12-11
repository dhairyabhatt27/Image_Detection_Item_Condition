"""REST API the delivery app can call.

    # PowerShell
    $env:ITEMCHECK_MODEL = "runs/exp/model.onnx"   # or best.pt, or "zero-shot"
    uvicorn itemcheck.api:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /health        -> model info
  POST /check-order   -> multipart form, field "files" repeated once per item photo
  POST /check-item    -> multipart form, single field "file"
Interactive docs at http://localhost:8000/docs
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from . import __version__

MAX_FILES = int(os.environ.get("ITEMCHECK_MAX_FILES", "20"))
MAX_BYTES = int(os.environ.get("ITEMCHECK_MAX_MB", "15")) * 1024 * 1024

_state: dict[str, Any] = {}


def _load() -> None:
    source = os.environ.get("ITEMCHECK_MODEL", "runs/exp/best.pt")
    if source == "zero-shot":
        from .zero_shot import ZeroShotPredictor
        _state["predictor"] = ZeroShotPredictor()
    else:
        from .predictor import load_predictor
        _state["predictor"] = load_predictor(source)
    _state["source"] = source


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load()
    yield
    _state.clear()


app = FastAPI(title="Item condition check", version=__version__, lifespan=lifespan)


async def _read(files: list[UploadFile]) -> tuple[list[bytes], list[str]]:
    if not files:
        raise HTTPException(400, "Send at least one image")
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"At most {MAX_FILES} images per request")
    blobs, names = [], []
    for i, f in enumerate(files):
        data = await f.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{f.filename or i}: larger than {MAX_BYTES // (1024 * 1024)} MB")
        if not data:
            raise HTTPException(400, f"{f.filename or i}: empty file")
        blobs.append(data)
        names.append(f.filename or f"item_{i + 1}")
    return blobs, names


def _run(blobs: list[bytes], names: list[str]) -> dict[str, Any]:
    predictor = _state["predictor"]
    try:
        return predictor.check_order(blobs, names)
    except (OSError, ValueError) as e:  # PIL raises these for files that are not images
        raise HTTPException(400, f"Could not read one of the images: {e}") from e


@app.get("/health")
def health() -> dict[str, Any]:
    p = _state.get("predictor")
    return {
        "status": "ok" if p else "loading",
        "version": __version__,
        "model": _state.get("source"),
        "labels": p.label_names if p else None,
        "thresholds": p.thresholds if p else None,
    }


@app.post("/check-order")
async def check_order(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    blobs, names = await _read(files)
    return await run_in_threadpool(_run, blobs, names)  # keep the event loop free during inference


@app.post("/check-item")
async def check_item(file: UploadFile = File(...)) -> dict[str, Any]:
    blobs, names = await _read([file])
    return (await run_in_threadpool(_run, blobs, names))["items"][0]
