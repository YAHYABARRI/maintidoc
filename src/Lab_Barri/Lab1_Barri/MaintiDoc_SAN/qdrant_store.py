"""Stockage vectoriel Qdrant local persistant de MaintiDoc."""
from __future__ import annotations

import io
import os
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from qdrant_client import QdrantClient, models

APP_DIR = Path(__file__).resolve().parent
QDRANT_PATH = Path(
    os.getenv("MAINTIDOC_QDRANT_PATH", str(APP_DIR / "qdrant_storage"))
).expanduser()
TEXT_COLLECTION = os.getenv("QDRANT_TEXT_COLLECTION", "maintidoc_text_tables")
IMAGE_COLLECTION = os.getenv("QDRANT_IMAGE_COLLECTION", "maintidoc_images")


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(QDRANT_PATH))


@lru_cache(maxsize=1)
def get_text_embedder():
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name="BAAI/bge-m3", device="cpu")


@lru_cache(maxsize=1)
def get_clip():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/clip-ViT-B-32", device="cpu")


def document_filter(document: str, digest: str | None = None) -> models.Filter:
    conditions = [
        models.FieldCondition(
            key="document_name", match=models.MatchValue(value=document)
        )
    ]
    if digest is not None:
        conditions.append(
            models.FieldCondition(
                key="document_sha256", match=models.MatchValue(value=digest)
            )
        )
    return models.Filter(must=conditions)


def point_id(kind: str, document: str, digest: str, evidence_id: str) -> str:
    value = f"maintidoc:{kind}:{document}:{digest}:{evidence_id}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, value))


def ensure_collection(client: QdrantClient, name: str, vector_size: int) -> None:
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=vector_size, distance=models.Distance.COSINE
            ),
        )
        return
    configured = client.get_collection(name).config.params.vectors
    configured_size = configured.size if hasattr(configured, "size") else None
    if configured_size != vector_size:
        raise RuntimeError(
            f"La collection {name!r} utilise {configured_size} dimensions; "
            f"le modèle courant en produit {vector_size}."
        )


def delete_document_points(client: QdrantClient, name: str, document: str) -> None:
    if client.collection_exists(name):
        client.delete(
            collection_name=name,
            points_selector=models.FilterSelector(
                filter=document_filter(document)
            ),
            wait=True,
        )


def _payload(record: dict, document: str, digest: str) -> dict:
    return {
        "evidence_id": record["id"],
        "page": int(record["page"]),
        "type": record["type"],
        "document_name": document,
        "document_sha256": digest,
    }


def upsert_text_index(document: str, digest: str, records: list[dict]) -> None:
    client = get_qdrant_client()
    if not records:
        delete_document_points(client, TEXT_COLLECTION, document)
        return
    vectors = get_text_embedder().get_text_embedding_batch(
        [record["text"] for record in records], show_progress=False
    )
    ensure_collection(client, TEXT_COLLECTION, len(vectors[0]))
    delete_document_points(client, TEXT_COLLECTION, document)
    client.upsert(
        collection_name=TEXT_COLLECTION,
        points=[
            models.PointStruct(
                id=point_id("text", document, digest, record["id"]),
                vector=vector,
                payload={**_payload(record, document, digest), "text": record["text"]},
            )
            for record, vector in zip(records, vectors)
        ],
        wait=True,
    )


def upsert_image_index(document: str, digest: str, records: list[dict]) -> None:
    client = get_qdrant_client()
    if not records:
        delete_document_points(client, IMAGE_COLLECTION, document)
        return
    images = [Image.open(io.BytesIO(record["bytes"])).convert("RGB") for record in records]
    try:
        vectors = np.asarray(
            get_clip().encode(images, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
    finally:
        for image in images:
            image.close()
    ensure_collection(client, IMAGE_COLLECTION, int(vectors.shape[1]))
    delete_document_points(client, IMAGE_COLLECTION, document)
    client.upsert(
        collection_name=IMAGE_COLLECTION,
        points=[
            models.PointStruct(
                id=point_id("image", document, digest, record["id"]),
                vector=vector.tolist(),
                payload={
                    **_payload(record, document, digest),
                    "width": record.get("width"),
                    "height": record.get("height"),
                },
            )
            for record, vector in zip(records, vectors)
        ],
        wait=True,
    )


def text_search(query: str, document: str, digest: str, top_k: int = 8) -> list[dict]:
    client = get_qdrant_client()
    if not client.collection_exists(TEXT_COLLECTION):
        return []
    hits = client.query_points(
        collection_name=TEXT_COLLECTION,
        query=get_text_embedder().get_query_embedding(query),
        query_filter=document_filter(document, digest),
        limit=top_k,
        with_payload=True,
    ).points
    return [_hit(point, rank, include_text=True) for rank, point in enumerate(hits, 1)]


def image_search(query: str, document: str, digest: str, top_k: int = 6) -> list[dict]:
    client = get_qdrant_client()
    if not client.collection_exists(IMAGE_COLLECTION):
        return []
    vector = np.asarray(
        get_clip().encode([query], normalize_embeddings=True), dtype=np.float32
    )[0]
    hits = client.query_points(
        collection_name=IMAGE_COLLECTION,
        query=vector.tolist(),
        query_filter=document_filter(document, digest),
        limit=top_k,
        with_payload=True,
    ).points
    return [_hit(point, rank) for rank, point in enumerate(hits, 1)]


def _hit(point, rank: int, include_text: bool = False) -> dict:
    payload = point.payload or {}
    result = {
        "id": payload.get("evidence_id"),
        "page": int(payload.get("page", 0)),
        "rank": rank,
        "score": float(point.score or 0),
        "type": payload.get("type"),
        "document": payload.get("document_name"),
        "sha256": payload.get("document_sha256"),
    }
    if include_text:
        result["text"] = payload.get("text", "")
    return result


def close_qdrant_client() -> None:
    if get_qdrant_client.cache_info().currsize:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()
