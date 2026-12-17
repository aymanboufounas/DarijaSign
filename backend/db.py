"""Single-user workstation schema, PostgreSQL in production and SQLite in isolated tests."""

import os

import sqlalchemy as sa

from settings import ROOT

metadata = sa.MetaData()


def table(name, *columns):
    return sa.Table(
        name,
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        *columns,
        sa.Column("created", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )


def col(name, kind=sa.Text, **kwargs):
    return sa.Column(name, kind, nullable=False, **kwargs)


def ref(key, target):
    return sa.Column(key, sa.ForeignKey(target + ".id"), nullable=False)


users = table("users", col("alias", unique=True))
signers = table("signers", col("alias", unique=True))
datasets = table("datasets", col("name", unique=True), col("source"), col("license"))
samples = table(
    "video_samples",
    ref("dataset_id", "datasets"),
    ref("signer_id", "signers"),
    col("path", unique=True),
    col("sha256", unique=True),
    col("consent", sa.Boolean),
    col("conditions", sa.JSON),
)
labels = table("sign_labels", col("code", unique=True), col("gloss"))
annotations = table(
    "annotations",
    ref("sample_id", "video_samples"),
    ref("label_id", "sign_labels"),
    col("kind"),
    col("translations", sa.JSON),
    col("reviewed", sa.Boolean),
)
jobs = table(
    "training_jobs", col("run", unique=True), col("config", sa.JSON), col("status")
)
models = table("models", col("run", unique=True), col("spec", sa.JSON))
metrics = table("model_metrics", ref("model_id", "models"), col("results", sa.JSON))
history = table("translation_history", col("language"), col("content"), col("voice"))
audio = table("audio_files", ref("history_id", "translation_history"), col("path"))
settings = table(
    "application_settings", ref("user_id", "users"), col("preferences", sa.JSON)
)


def connect():
    url = os.getenv("DATABASE_URL") or sa.URL.create(
        "postgresql+psycopg",
        username="studio",
        database="studio",
        query={"host": str(ROOT / "data/processed/pgsocket")},
    )
    return sa.create_engine(url, pool_pre_ping=True)
