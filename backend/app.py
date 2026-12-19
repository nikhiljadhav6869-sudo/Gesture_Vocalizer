from contextlib import asynccontextmanager
import asyncio
import io
import logging
import sqlite3
from threading import BoundedSemaphore, Lock
from typing import Annotated, Literal

import cv2
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field, StringConstraints
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
import numpy as np
from . import personal
from .features import DIM, HAND, Extractor, signing_space
from .model import LANGUAGES, ROOT, catalog, classify, load

Lang = Literal["asl", "isl"]
Coordinate = Annotated[float, Field(ge=-10, le=10, allow_inf_nan=False)]
Frame = Annotated[list[Coordinate], Field(min_length=DIM, max_length=DIM)]
Window = Annotated[list[Frame], Field(min_length=1, max_length=36)]
Phrase = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]
graph = None
slot = BoundedSemaphore(1)
graph_lock = Lock()


def get_tracker():
    global graph
    with graph_lock:
        if graph is None:
            graph = Extractor()
        return graph


async def warm_tracker():
    try:
        await run_in_threadpool(get_tracker)
    except Exception:
        # Keep the library and shortcuts available. A camera request can retry.
        logging.getLogger(__name__).warning("Tracker warmup failed", exc_info=True)


@asynccontextmanager
async def lifespan(app):
    global graph
    # Initialize the landmark graph during language selection, without camera access.
    warmup = asyncio.create_task(warm_tracker())
    try:
        yield
    finally:
        await warmup
        if graph:
            graph.close()
            graph = None


app = FastAPI(title="Gesture Vocalizer", version="1.0", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"],
)


@app.middleware("http")
async def protect_local_profile(request: Request, call_next):
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse(
                {"detail": "Use the local workspace for camera and profile requests."},
                status_code=403,
            )
    response = await call_next(request)
    if request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    return response


def status(lang):
    model, reason = load(lang)
    source = catalog(lang)
    rejection_source = model[0].get("rejection_corpus") if model else None
    attribution = source["source"]
    terms = source["terms"]
    if rejection_source:
        attribution += (
            " Background examples for rejecting unsupported signs: "
            + rejection_source["source"]
        )
        terms += " Background examples: " + rejection_source["terms"]
    return {
        "id": lang,
        "name": LANGUAGES[lang],
        "ready": model is not None,
        "model_id": model[0]["model_id"] if model else None,
        "reason": reason,
        "supported": model[0]["supported_signs"] if model else [],
        "confirmations": model[0]["confirmations"] if model else 3,
        "evaluation": model[0]["evaluation"] if model else None,
        "source": attribution,
        "terms": terms,
    }


@app.get("/api/languages")
def languages():
    return [status(lang) for lang in LANGUAGES]


@app.get("/api/{lang}/model")
def model_status(lang: Lang):
    return status(lang)


@app.get("/api/{lang}/vocabulary")
def vocabulary(lang: Lang):
    return catalog(lang)["entries"]


def extract(raw):
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "JPEG" or max(image.size) > 1280 or min(image.size) < 16:
                raise ValueError()
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError()
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            422, "Expected a JPEG frame with sides between 16 and 1280 pixels."
        ) from exc
    try:
        tracker = get_tracker()
    except Exception as exc:
        raise HTTPException(
            503,
            "Landmark tracker could not load. Reinstall the pinned MediaPipe wheel and restart.",
        ) from exc
    vec, quality = tracker.frame(bgr)
    raised = signing_space(vec)
    return {
        "features": vec.round(4).tolist(),
        "signing_hands": int(raised[0] > 0) + int(raised[HAND] > 0),
        **quality,
    }


@app.post("/api/{lang}/frame")
async def frame(lang: Lang, request: Request):
    if not slot.acquire(blocking=False):
        return Response(status_code=429)
    try:
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 500_000:
                raise HTTPException(413, "Camera frame too large")
            raw.extend(chunk)
        return await run_in_threadpool(extract, raw)
    finally:
        slot.release()


class Prediction(BaseModel):
    frames: Window
    mode: Literal["standard", "personal"] = "standard"


@app.post("/api/{lang}/predict")
def prediction(lang: Lang, body: Prediction):
    if body.mode == "personal":
        return personal.predict(lang, body.frames)
    model, reason = load(lang)
    if not model:
        raise HTTPException(503, reason)
    return {**classify(body.frames, model), "model_id": model[0]["model_id"]}


class Name(BaseModel):
    phrase: Phrase
    hindi: Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)] = ""


class Teaching(Name):
    examples: Annotated[list[Window], Field(min_length=3, max_length=5)]
    test: Window
    activate: bool = False


@app.get("/api/{lang}/gestures")
def gestures(lang: Lang):
    return personal.list_items(lang)


@app.post("/api/{lang}/gestures")
def teach(lang: Lang, body: Teaching):
    try:
        return personal.teach(lang, body.phrase, body.hindi, body.examples, body.test, body.activate)
    except personal.ShortcutConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            409, "A shortcut with that phrase already exists in this profile."
        ) from exc


@app.put("/api/{lang}/gestures/{key}")
def rename(lang: Lang, key: str, body: Name):
    try:
        with personal.db() as con:
            changed = con.execute(
                "UPDATE gestures SET phrase=?,hindi=? WHERE lang=? AND id=?",
                (body.phrase, body.hindi, lang, key),
            ).rowcount
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "This phrase already exists.") from exc
    if not changed:
        raise HTTPException(404, "Shortcut not found")
    return {"updated": True}


@app.delete("/api/{lang}/gestures/{key}")
def remove(lang: Lang, key: str):
    with personal.db() as con:
        changed = con.execute(
            "DELETE FROM gestures WHERE lang=? AND id=?", (lang, key)
        ).rowcount
    if not changed:
        raise HTTPException(404, "Shortcut not found")
    return {"deleted": True}


dist = ROOT / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
