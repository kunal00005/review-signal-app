"""Only aggregate labels and explicit corrections are stored server-side."""

import os
from collections import Counter

from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, select

metadata = MetaData()
events = Table(
    "predictions",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("version", String(32)),
    Column("label", String(12)),
)
feedback = Table(
    "feedback",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("version", String(32)),
    Column("label", String(12)),
    Column("correction", String(12)),
)


def connect(url=None):
    url = url or os.getenv("DATABASE_URL", "sqlite:///sentiment.db")
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    options = {"connect_timeout": 5} if url.startswith("postgresql+") else {}
    db = create_engine(
        url, pool_pre_ping=True, connect_args=options, hide_parameters=True
    )
    metadata.create_all(db)
    return db


def record(db, rows):
    with db.begin() as conn:
        conn.execute(
            events.insert(),
            [{"version": r["model_version"], "label": r["sentiment"]} for r in rows],
        )


def monitor(db, info):
    with db.connect() as conn:
        rows = conn.scalars(
            select(events.c.label)
            .where(events.c.version == info["version"])
            .order_by(events.c.id.desc())
            .limit(500)
        ).all()
    counts = Counter(rows)
    ref = dict(zip(info["classes"], info["reference"]))
    ref_total = sum(ref.values())
    distance = (
        0.5
        * sum(
            abs(counts[k] / len(rows) - ref.get(k, 0) / ref_total)
            for k in set(ref) | set(counts)
        )
        if len(rows) >= 50
        else None
    )
    return {
        "counts": counts,
        "size": len(rows),
        "distance": distance,
        "alert": distance is not None and distance > 0.2,
    }
