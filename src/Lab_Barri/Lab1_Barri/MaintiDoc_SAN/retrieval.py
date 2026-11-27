"""Recherche hybride, RRF, sélection de preuves et validation des citations."""
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np

from qdrant_store import image_search, text_search

TEXT_RERANKER_NAME = os.getenv(
    "MAINTIDOC_TEXT_RERANKER", "BAAI/bge-reranker-v2-m3"
)


@lru_cache(maxsize=1)
def get_text_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(TEXT_RERANKER_NAME, max_length=512, device="cpu")


def rerank_text_hits(query: str, hits: list[dict], top_k: int = 8) -> list[dict]:
    if not hits:
        return []
    candidates = [hit for hit in hits if hit.get("text")]
    if not candidates:
        return [dict(hit, rank=rank) for rank, hit in enumerate(hits[:top_k], 1)]
    try:
        scores = np.asarray(
            get_text_reranker().predict(
                [(query, hit["text"]) for hit in candidates]
            ),
            dtype=float,
        ).reshape(-1)
        ranked = sorted(
            zip(candidates, scores.tolist()), key=lambda item: item[1], reverse=True
        )[:top_k]
        return [
            dict(
                hit,
                rank=rank,
                rerank_score=float(score),
                retrieval_rank=hit.get("rank"),
            )
            for rank, (hit, score) in enumerate(ranked, 1)
        ]
    except Exception:
        return [dict(hit, rank=rank) for rank, hit in enumerate(hits[:top_k], 1)]


def rank_clip_hits(hits: list[dict], top_k: int = 6) -> list[dict]:
    best_by_id: dict[str, dict] = {}
    for hit in hits:
        evidence_id = hit.get("id")
        if not evidence_id:
            continue
        previous = best_by_id.get(evidence_id)
        if previous is None or (hit.get("score") or 0) > (previous.get("score") or 0):
            best_by_id[evidence_id] = hit
    ordered = sorted(
        best_by_id.values(),
        key=lambda hit: (-(hit.get("score") or 0), hit.get("rank", 0)),
    )[:top_k]
    return [
        dict(hit, rank=rank, clip_rank=rank, retrieval_rank=hit.get("rank"))
        for rank, hit in enumerate(ordered, 1)
    ]


def fuse_rrf(text_hits: list[dict], visual_hits: list[dict], k: int = 60) -> list[dict]:
    totals: dict[int, float] = {}
    contributors: dict[int, list[str]] = {}
    evidence_ids: dict[int, list[str]] = {}
    for source, hits in (("texte", text_hits), ("visuel", visual_hits)):
        pages_seen = set()
        for hit in hits:
            page = int(hit["page"])
            if page in pages_seen:
                continue
            pages_seen.add(page)
            totals[page] = totals.get(page, 0.0) + 1.0 / (k + hit["rank"])
            contributors.setdefault(page, []).append(source)
            evidence_ids.setdefault(page, [])
            if hit.get("id") and hit["id"] not in evidence_ids[page]:
                evidence_ids[page].append(hit["id"])
    return [
        {
            "page": page,
            "rrf": score,
            "sources": sorted(set(contributors[page])),
            "evidence_ids": evidence_ids.get(page, []),
        }
        for page, score in sorted(totals.items(), key=lambda item: -item[1])
    ]


def hybrid_search(
    question: str,
    visual_query: str,
    document: str,
    digest: str,
    text_candidate_k: int = 24,
    image_candidate_k: int = 12,
    text_top_k: int = 8,
    image_top_k: int = 6,
):
    text_hits = rerank_text_hits(
        question,
        text_search(question, document, digest, top_k=text_candidate_k),
        top_k=text_top_k,
    )
    raw_images = (
        image_search(visual_query, document, digest, top_k=image_candidate_k)
        if visual_query.strip()
        else []
    )
    image_hits = rank_clip_hits(raw_images, top_k=image_top_k)
    return text_hits, image_hits, fuse_rrf(text_hits, image_hits)


def select_evidence(
    pages: list[dict],
    text_records: list[dict],
    table_records: list[dict],
    image_records: list[dict],
    ocr_records: list[dict] | None = None,
    max_images: int = 1,
    max_chars: int = 8500,
    max_text_per_page: int = 2,
):
    ocr_records = ocr_records or []
    text_like = [*text_records, *table_records, *ocr_records]
    by_id = {record["id"]: record for record in [*text_like, *image_records]}
    selected_ids: set[str] = set()
    seen_content: set[str] = set()
    evidence: list[dict] = []
    used_chars = 0
    for page_result in pages:
        page = page_result["page"]
        candidate_ids = page_result.get("evidence_ids", [])
        candidates = [by_id[item] for item in candidate_ids if item in by_id]
        candidates.extend(
            record
            for record in text_like
            if record["page"] == page and record["id"] not in candidate_ids
        )
        page_count = 0
        for record in candidates:
            if (
                record["id"] in selected_ids
                or record["type"] == "image"
                or page_count >= max_text_per_page
                or used_chars >= max_chars
            ):
                continue
            content = record.get("text", "").strip()
            excerpt = content[: min(2700, max_chars - used_chars)].strip()
            fingerprint = re.sub(r"\s+", " ", excerpt).lower()[:240]
            if not excerpt or fingerprint in seen_content:
                continue
            selected_ids.add(record["id"])
            seen_content.add(fingerprint)
            evidence.append(
                {
                    "id": record["id"],
                    "page": page,
                    "type": record["type"],
                    "content": excerpt,
                    "source": record.get("document"),
                    "sha256": record.get("sha256"),
                    "source_id": record.get("source_image_id"),
                }
            )
            used_chars += len(excerpt)
            page_count += 1
    chosen_images = []
    image_by_id = {record["id"]: record for record in image_records}
    for page_result in pages:
        candidates = [
            image_by_id[item]
            for item in page_result.get("evidence_ids", [])
            if item in image_by_id
        ]
        candidates.extend(
            record
            for record in image_records
            if record["page"] == page_result["page"]
            and record["id"] not in page_result.get("evidence_ids", [])
        )
        for record in candidates:
            if record["id"] in selected_ids or len(chosen_images) >= max_images:
                continue
            selected_ids.add(record["id"])
            chosen_images.append(record)
            evidence.append(
                {
                    "id": record["id"],
                    "page": record["page"],
                    "type": "image",
                    "content": f"Image originale ({record['width']}×{record['height']}).",
                    "source": record.get("document"),
                    "sha256": record.get("sha256"),
                    "source_id": record.get("source_image_id"),
                }
            )
            if len(chosen_images) >= max_images:
                break
    return evidence, chosen_images


def validate_citations(response: dict, evidence: list[dict]):
    valid_pages = {item["id"]: item["page"] for item in evidence}
    citations = response.get("citations", [])
    if not isinstance(citations, list):
        return [], [citations]
    accepted, rejected = [], []
    for citation in citations:
        exact = (
            isinstance(citation, dict)
            and isinstance(citation.get("id"), str)
            and isinstance(citation.get("page"), int)
            and not isinstance(citation.get("page"), bool)
            and valid_pages.get(citation["id"]) == citation["page"]
        )
        (accepted if exact else rejected).append(citation)
    return accepted, rejected
