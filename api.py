"""FastAPI entry point for the review dashboard and REST clients."""

import os
from collections import Counter
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text as sql
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app import runtime, store
from app.files import MAX_TEXT, export_csv, report
from app.predict import Predictor, translate_score
from app.uploads import reviews, table
from ml.data import ROOT, normalize

Mode = Literal["binary", "three"]
Label = Literal["Positive", "Negative", "Neutral", "Unknown"]
LIMIT = int(os.getenv("MAX_REQUEST_BYTES", "5242880"))
PUBLIC = os.getenv("PUBLIC_MODE") == "1"
DEMO = os.getenv("OPEN_DEMO") == "1" and not PUBLIC
fallback_lock = Lock()


def db_call(action):
    db = app.state.db
    try:
        return action(db)
    except OperationalError:
        if not DEMO or db.dialect.name != "postgresql":
            raise
        with fallback_lock:
            if app.state.db is db:
                app.state.db = store.connect("sqlite:///temporary.db")
                db.dispose()
        return action(app.state.db)


@asynccontextmanager
async def lifespan(app):
    app.state.traffic = runtime.Traffic()
    try:
        app.state.models = {mode: Predictor(mode) for mode in ("binary", "three")}
    except FileNotFoundError as e:
        raise RuntimeError("Missing model. Run python -m ml.train first.") from e
    try:
        app.state.db = store.connect()
    except OperationalError:
        if not DEMO:
            raise
        app.state.db = store.connect("sqlite:///temporary.db")
    try:
        yield
    finally:
        app.state.db.dispose()


app = FastAPI(
    title="Review Signal",
    version="2.0.0",
    lifespan=lifespan,
    docs_url=None if PUBLIC else "/docs",
    redoc_url=None if PUBLIC else "/redoc",
)


@app.middleware("http")
async def limits(request: Request, call_next):
    return await runtime.handle(request, call_next, LIMIT)


@app.get("/ready")
def ready():
    def probe(db):
        with db.connect() as conn:
            conn.execute(sql("SELECT 1"))

    try:
        db_call(probe)
    except SQLAlchemyError:
        return JSONResponse({"status": "unavailable"}, 503)
    return {"status": "ready"}


class Review(BaseModel):
    compare: bool = False
    engine: Literal["classic", "bert", "bert-tuned", "hybrid"] = "classic"
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    mode: Literal["binary", "three", "multilingual"] = "binary"
    explain: Literal["mask", "lime", "none"] = "mask"

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not normalize(value):
            raise ValueError("Enter a review containing words.")
        return value.strip()


class Correction(BaseModel):
    version: str = Field(pattern=r"^[a-zA-Z0-9-]{1,32}$")
    label: Label
    correction: Literal["Positive", "Negative", "Neutral"]


class Summary(BaseModel):
    labels: list[Label] = Field(min_length=1, max_length=5000)
    version: str = Field(pattern=r"^[a-zA-Z0-9-]{1,32}$")


@app.get("/health")
def health():
    return {"status": "ready", "models": list(app.state.models)}


@app.get("/api/v1/model/info")
def info(mode: Mode = "binary"):
    data = app.state.models[mode].info
    return {
        **data,
        "monitor": db_call(lambda db: store.monitor(db, data)),
        "storage": app.state.db.dialect.name if DEMO else None,
        "multilingual": bool(os.getenv("MULTILINGUAL_MODEL")),
        "hybrid": bool(
            app.state.models[mode].hybrid and os.getenv("MULTILINGUAL_MODEL")
        ),
        "public": PUBLIC,
        "hybrid_available": bool(
            app.state.models["three"].hybrid and os.getenv("MULTILINGUAL_MODEL")
        ),
    }


@app.post("/api/v1/predict")
def predict(review: Review):
    if DEMO and review.explain == "lime":
        raise HTTPException(422, "Use mask or none for the hosted demo.")
    english = app.state.models[
        "three" if review.mode == "multilingual" else review.mode
    ]
    if review.engine == "hybrid" and not english.hybrid:
        raise HTTPException(422, "Hybrid requires the audited three-class model.")
    bert = None
    if review.mode == "multilingual" or review.engine != "classic":
        if not os.getenv("MULTILINGUAL_MODEL"):
            raise HTTPException(503, "Multilingual model is not configured.")
        details = app.state.models[
            "three" if review.mode == "multilingual" else review.mode
        ].info
        tuned = review.engine == "bert-tuned"
        if tuned and "bert_weights" not in details:
            raise HTTPException(503, "Run the expanded benchmark first.")
        bert = translate_score(review.text, details, tuned)
        result = english.blend(review.text, bert) if review.engine == "hybrid" else bert
    else:
        model = app.state.models[review.mode]
        result = model.batch([review.text])[0]
        result["aspects"] = model.aspects(review.text)
        result["explanation"] = []
        if review.explain == "mask":
            result["explanation"] = model.explain(review.text, result["sentiment"])
        if review.explain == "lime" and result["sentiment"] != "Unknown":
            if len(review.text) > 800:
                raise HTTPException(400, "LIME is limited to 800 characters.")
            try:
                from lime.lime_text import LimeTextExplainer
            except ImportError:
                raise HTTPException(503, "Install the optional LIME dependency.")
            idx = model.labels.index(result["sentiment"])
            explanation = LimeTextExplainer(random_state=42).explain_instance(
                review.text,
                model.calibrated.predict_proba,
                labels=[idx],
                num_features=6,
                num_samples=250,
            )
            result["explanation"] = [
                {"word": w, "effect": float(e)}
                for w, e in explanation.as_list(label=idx)
            ]
    if review.compare:
        if not os.getenv("MULTILINGUAL_MODEL"):
            raise HTTPException(503, "Multilingual model is not configured.")
        classic = (
            result
            if review.engine == "classic" and review.mode != "multilingual"
            else english.batch([review.text])[0]
        )
        bert = bert or translate_score(review.text, english.info)
        scores = bert["probabilities"]
        decisions = {
            english.info["winner"]: classic["sentiment"],
            "Multilingual BERT": max(scores, key=scores.get),
        }
        if "bert_weights" in english.info:
            weights = dict(zip(english.labels, english.info["bert_weights"]))
            decisions["BERT · recall tuned"] = max(
                scores, key=lambda k: scores[k] * weights[k]
            )
        if english.hybrid:
            blended = (
                result
                if review.engine == "hybrid"
                else english.blend(review.text, bert)
            )
            decisions["Hybrid · experimental"] = blended["sentiment"]
        result["comparison"] = decisions
    result.pop("stars", None)
    db_call(lambda db: store.record(db, [result]))
    return result


@app.post("/api/v1/files/preview")
def preview(file: UploadFile):
    """Inspect columns and three sample rows without recording predictions."""
    fields, rows, column = table(file)
    return {
        "columns": fields,
        "column": column,
        "size": len(rows),
        "sample": [[v[:180] for v in row] for row in rows[:3]],
    }


@app.post("/api/v1/predict/bulk")
def bulk(
    file: UploadFile,
    mode: Mode = "binary",
    output: Literal["json", "csv"] = "json",
    column: str | None = None,
):
    """Analyze CSV, TSV, XLSX, TXT, DOCX, JSON, JSONL or NDJSON. Set column to override detection."""
    rows, texts = reviews(file, column)
    model = app.state.models[mode]
    results = []
    for i in range(0, len(rows), 128):
        results.extend(model.batch(texts[i : i + 128]))
    db_call(lambda db: store.record(db, results))
    if output == "csv":
        return export_csv(rows, results)
    return {
        "counts": Counter(r["sentiment"] for r in results),
        "rows": [dict(text=text, **r) for text, r in zip(texts, results)],
        "columns": list(rows[0]),
        "original": [list(row.values()) for row in rows],
    }


@app.post("/api/v1/feedback", status_code=201)
def correct(data: Correction):
    def insert(db):
        with db.begin() as conn:
            conn.execute(store.feedback.insert().values(**data.model_dump()))

    db_call(insert)
    return {"saved": True}


class Totals(BaseModel):
    counts: dict[Label, int] = Field(min_length=1, max_length=4)
    version: str = Field(pattern=r"^[a-zA-Z0-9-]{1,32}$")


@app.post("/api/v1/report/counts")
def pdf_counts(data: Totals):
    """Render a PDF for on-device predictions without collecting individual reviews."""
    if min(data.counts.values()) < 0 or not 1 <= sum(data.counts.values()) <= 1_000_000:
        raise HTTPException(422, "Expected 1 to 1,000,000 total reviews.")
    return report(data.counts, data.version)


@app.post("/api/v1/report")
def pdf(data: Summary):
    return report(data.labels, data.version)


@app.get("/sample.csv")
def sample():
    return FileResponse(ROOT / "Data/SentimentBulk.csv", filename="Sample.csv")


dist = ROOT / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
