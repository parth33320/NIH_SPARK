from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from common.io_adapters import read_records, write_records
from common.local_llm import OfflineLLMBackend, load_offline_llm
from common.logging_utils import get_logger

logger = get_logger("pubmed.task166")

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "were", "was", "are",
    "which", "into", "using", "based", "study", "trial", "patients", "clinical",
    "approval", "guideline", "fda", "approved", "what", "who", "when", "where",
}


def expand_provenance_query(query: str, llm: OfflineLLMBackend | None = None) -> list[str]:
    """Downstream-to-origin query expansion: maps indirect attribution cues into origin-focused lexical queries."""
    q_clean = query.strip()
    variants = [q_clean]

    stripped = re.sub(
        r"\b(fda\s+approv\w*|clinical\s+guideline\w*|breakthrough\s+therapy|landmark\s+trial|pivotal\s+study)\b",
        " ",
        q_clean,
        flags=re.IGNORECASE,
    )
    stripped = " ".join(stripped.split())
    if stripped and stripped.lower() != q_clean.lower():
        variants.append(stripped)

    acronyms = re.findall(r"\b[A-Z][A-Z0-9\-]{2,}\b", q_clean)
    content_tokens = [
        t for t in re.findall(r"[a-zA-Z0-9\-]{3,}", q_clean.lower())
        if t not in STOPWORDS
    ]
    if acronyms or content_tokens:
        origin_terms = list(dict.fromkeys([*acronyms, *content_tokens[:8], "randomized", "phase", "efficacy"]))
        variants.append(" ".join(origin_terms))

    if llm is not None:
        extra = llm.generate_json(
            f"Expand downstream medical attribution query into canonical origin trial terms: {q_clean}",
            schema_hint="provenance_expansion",
        )
        if isinstance(extra.get("expanded_query"), str) and extra["expanded_query"].strip():
            variants.append(extra["expanded_query"].strip())

    return list(dict.fromkeys(v for v in variants if v))


def retrieve_provenance_candidates(
    conn: sqlite3.Connection,
    query: str,
    llm: OfflineLLMBackend | None = None,
    pool_k: int = 25,
) -> list[dict[str, Any]]:
    """Stage 1: Multi-query BM25F + RRF. Stage 2: Provenance reranker prioritizing primary discovery studies."""
    query_variants = expand_provenance_query(query, llm=llm)
    rrf_scores: dict[str, float] = {}
    rrf_k = 60.0

    for variant in query_variants:
        fts_query = _to_fts5_or_query(variant)
        if not fts_query:
            continue
        rows = conn.execute(
            """
            SELECT pmcid, bm25(fts_articles, 4.0, 2.5, 2.0, 1.5, 1.0) AS rank_score
            FROM fts_articles
            WHERE fts_articles MATCH ?
            ORDER BY rank_score ASC
            LIMIT ?
            """,
            (fts_query, pool_k),
        ).fetchall()
        for rank_idx, row in enumerate(rows, start=1):
            pmcid = row["pmcid"]
            rrf_scores[pmcid] = rrf_scores.get(pmcid, 0.0) + (1.0 / (rrf_k + rank_idx))

    if not rrf_scores:
        return []

    query_terms = {
        t for t in re.findall(r"[a-z0-9]{3,}", query.lower())
        if t not in STOPWORDS
    }

    reranked: list[dict[str, Any]] = []
    for pmcid, rrf in rrf_scores.items():
        art = conn.execute("SELECT * FROM articles WHERE pmcid = ?", (pmcid,)).fetchone()
        if art is None:
            continue

        title_lower = (art["title"] or "").lower()
        abstract_lower = (art["abstract"] or "").lower()
        results_lower = (art["results"] or "").lower()
        pub_type_lower = (art["pub_type"] or "").lower()

        doc_tokens = set(re.findall(r"[a-z0-9]{3,}", f"{title_lower} {abstract_lower} {results_lower}"))
        coverage = (len(query_terms & doc_tokens) / len(query_terms)) if query_terms else 0.0

        provenance_multiplier = 1.0
        if "review" in pub_type_lower or "systematic review" in title_lower or "meta-analysis" in title_lower:
            provenance_multiplier = 0.72
        elif any(k in f"{title_lower} {abstract_lower}" for k in ("randomized", "phase iii", "phase 3", "first-in-human", "we report", "trial")):
            provenance_multiplier = 1.25

        final_score = (rrf * 10.0 + coverage) * provenance_multiplier
        reranked.append({
            "pmcid": art["pmcid"],
            "pmid": art["pmid"],
            "title": art["title"],
            "pub_year": art["pub_year"],
            "score": round(final_score, 6),
        })

    reranked.sort(key=lambda item: (-item["score"], item["pmcid"]))
    return reranked


def run_task166(
    db_path: str | Path,
    queries_path: str | Path,
    output_path: str | Path,
    model_path: str | None = None,
    top_k: int = 5,
) -> int:
    llm = load_offline_llm(model_path=model_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    queries = list(read_records(queries_path, task_id=166))

    def _generate() -> Any:
        for q in queries:
            qid = str(q.get("query_id") or q.get("id") or "q0")
            qtext = str(q.get("query") or q.get("text") or "")
            candidates = retrieve_provenance_candidates(conn, qtext, llm=llm, pool_k=25)[:top_k]
            yield {
                "query_id": qid,
                "query": qtext,
                "ranked_pmcids": [c["pmcid"] for c in candidates],
                "ranked_pmids": [c["pmid"] for c in candidates if c["pmid"]],
                "results": candidates,
            }

    written = write_records(output_path, _generate(), task_id=166)
    conn.close()
    logger.info("Task 166 wrote %d provenance rankings to %s", written, output_path)
    return written


def _to_fts5_or_query(text: str) -> str:
    tokens = [
        t for t in re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
        if t not in STOPWORDS
    ]
    unique_tokens = list(dict.fromkeys(tokens))[:16]
    if not unique_tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in unique_tokens)
