from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from common.io_adapters import read_records, write_records
from common.local_llm import OfflineLLMBackend, load_offline_llm
from common.logging_utils import get_logger
from pubmed.task166_provenance import retrieve_provenance_candidates

logger = get_logger("pubmed.task199")

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_biomedical_sentences(text: str) -> list[str]:
    """Deterministic sentence segmenter preserving common biomedical abbreviations."""
    protected = (
        text.replace("et al.", "et al<DOT>")
        .replace("vs.", "vs<DOT>")
        .replace("e.g.", "e<DOT>g<DOT>")
        .replace("i.e.", "i<DOT>e<DOT>")
        .replace("Dr.", "Dr<DOT>")
        .replace("Fig.", "Fig<DOT>")
    )
    raw_sents = SENTENCE_SPLIT_RE.split(protected.strip())
    cleaned = [
        s.replace("<DOT>", ".").strip()
        for s in raw_sents
        if len(s.strip()) >= 20
    ]
    return cleaned


def extract_atomic_nugget(sentence: str) -> dict[str, Any]:
    """Extract PICO cues and effect polarity for CCA clustering."""
    s_lower = sentence.lower()

    if any(k in s_lower for k in ("no significant difference", "did not improve", "failed to", "no benefit", "not associated", "null effect")):
        direction = "negative"
    elif any(k in s_lower for k in ("significantly reduced", "significantly improved", "increased survival", "superior", "lower risk", "associated with reduced", "effective")):
        direction = "positive"
    else:
        direction = "neutral"

    metrics = re.findall(
        r"(?:hr|or|rr|p)\s*[=<>]\s*[0-9.]+|\b\d+(?:\.\d+)?%",
        s_lower,
    )
    return {
        "effect_direction": direction,
        "quantitative_spans": metrics,
    }


def synthesize_grounded_response(
    conn: sqlite3.Connection,
    query: str,
    llm: OfflineLLMBackend | None = None,
    max_articles: int = 5,
    entailment_threshold: float = 0.55,
) -> dict[str, Any]:
    """Task 199: Open-Ended Exploratory Synthesis. Returns exact keys: response_str, sentences, references."""
    backend = llm or load_offline_llm()
    candidates = retrieve_provenance_candidates(conn, query, llm=backend, pool_k=20)[:max_articles]

    if not candidates:
        return {
            "response_str": "",
            "sentences": [],
            "references": [],
        }

    query_terms = {
        t for t in re.findall(r"[a-z0-9]{3,}", query.lower())
        if len(t) >= 3
    }

    evidence_pool: list[dict[str, Any]] = []
    for cand in candidates:
        art = conn.execute("SELECT * FROM articles WHERE pmcid = ?", (cand["pmcid"],)).fetchone()
        if art is None:
            continue
        source_passage = f"{art['results']} {art['abstract']}".strip()
        for sent in split_biomedical_sentences(source_passage):
            s_tokens = set(re.findall(r"[a-z0-9]{3,}", sent.lower()))
            overlap = (len(query_terms & s_tokens) / len(query_terms)) if query_terms else 0.0
            if overlap < 0.15:
                continue
            nugget = extract_atomic_nugget(sent)
            evidence_pool.append({
                "pmcid": art["pmcid"],
                "pmid": art["pmid"],
                "excerpt": sent,
                "overlap": overlap,
                "direction": nugget["effect_direction"],
            })

    evidence_pool.sort(key=lambda x: (-x["overlap"], x["pmcid"]))

    selected_sentences: list[str] = []
    cited_references: list[str] = []
    seen_directions: set[str] = set()
    used_excerpts: set[str] = set()

    for item in evidence_pool:
        if len(selected_sentences) >= 5:
            break
        excerpt = item["excerpt"]
        if excerpt in used_excerpts:
            continue

        if len(selected_sentences) >= 2 and item["direction"] in seen_directions and len(evidence_pool) > 3:
            has_unseen = any(e["direction"] not in seen_directions for e in evidence_pool)
            if has_unseen:
                continue

        pmcid = item["pmcid"]
        candidate_sentence = f"{excerpt.rstrip('.')} [{pmcid}]."

        entailment_score = backend.verify_entailment(premise=excerpt, hypothesis=candidate_sentence)
        if entailment_score < entailment_threshold:
            continue

        used_excerpts.add(excerpt)
        seen_directions.add(item["direction"])
        selected_sentences.append(candidate_sentence)
        if pmcid not in cited_references:
            cited_references.append(pmcid)

    response_str = " ".join(selected_sentences)
    return {
        "response_str": response_str,
        "sentences": selected_sentences,
        "references": cited_references,
    }


def run_task199(
    db_path: str | Path,
    queries_path: str | Path,
    output_path: str | Path,
    model_path: str | None = None,
) -> int:
    llm = load_offline_llm(model_path=model_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    queries = list(read_records(queries_path, task_id=199))

    def _generate() -> Any:
        for q in queries:
            qid = str(q.get("query_id") or q.get("id") or "q0")
            qtext = str(q.get("query") or q.get("text") or "")
            syn = synthesize_grounded_response(conn, qtext, llm=llm)
            yield {
                "query_id": qid,
                "query": qtext,
                "response_str": syn["response_str"],
                "sentences": syn["sentences"],
                "references": syn["references"],
            }

    written = write_records(output_path, _generate(), task_id=199)
    conn.close()
    logger.info("Task 199 wrote %d grounded syntheses to %s", written, output_path)
    return written
