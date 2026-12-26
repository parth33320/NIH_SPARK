from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from common.io_adapters import read_records, write_records
from common.local_llm import OfflineLLMBackend, load_offline_llm
from common.logging_utils import get_logger
from common.submission_schema import build_task199_record, resolve_metadata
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


MAX_BODY_WORDS = 100  # SOP target is 50-100 words; stop adding evidence sentences past the upper end


def clean_prose(text: str) -> str:
    """Strip markdown characters and non-citation square brackets so the response body stays plain prose."""
    out = re.sub(r"[*_`#]+", "", text)
    out = out.replace("[", "(").replace("]", ")")
    out = re.sub(r"^\s*[-\u2022]\s+", "", out)
    return " ".join(out.split())


MIN_POOL = 12  # when few sentences pass the lexical prefilter, the best lexical matches still go to the cross-encoder
MAX_POOL = 60  # cap on sentences scored by the cross-encoder per query
CONFLICT_CANDIDATES = 20  # unselected sentences checked against each selected one


MIN_RELEVANCE = 0.05  # cross-encoder sigmoid floor: "every sentence must contribute directly to answering" (SOP)


def _window(sentences: list[str], i: int) -> str:
    """
    Premise for the entailment check: the PRECEDING sentence plus the sentence (so 'it' / 'this treatment' resolves).
    Never the following sentence: measured on nli-deberta-v3-xsmall, entailment of a verbatim sentence falls from 0.99
    to 0.004-0.2 when unrelated text follows it in the premise, but stays 0.99 when the context comes first.
    """
    return " ".join(sentences[max(0, i - 1):i + 1])


def synthesize_grounded_response(
    conn: sqlite3.Connection,
    query: str,
    llm: OfflineLLMBackend | None = None,
    max_articles: int = 5,
    entailment_threshold: float = 0.55,
    conflict_threshold: float = 0.7,
) -> dict[str, Any]:
    """
    Task 199: grounded synthesis. Returns
      sentences:  [{'text': <plain sentence>, 'reference_ids': ['1']}]
      references: [{'reference_id': '1', 'ref_excerpt': <verbatim passage>, 'record_id': 'PMID: ..'|'PMCID: ..'}]
      conflicts:  [{'a': '1', 'b': '3', 'p_contradiction': 0.97}]   (internal; not part of the submission row)
    Every selected passage gets its own reference_id, even when it comes from the same article.
    Empty lists mean "Unanswerable".

    Stages: retrieval (see retrieve_provenance_candidates) -> lexical prefilter -> cross-encoder relevance ordering ->
    greedy selection under the word budget with an NLI entailment gate -> NLI conflict check, which also pulls in
    one contradicting passage from a different source when the budget allows (the SOP asks to acknowledge disagreement).
    """
    backend = llm or load_offline_llm()
    candidates = retrieve_provenance_candidates(conn, query, llm=backend, pool_k=20)[:max_articles]
    if not candidates:
        return {"sentences": [], "references": [], "conflicts": []}
    query_terms = {t for t in re.findall(r"[a-z0-9]{3,}", query.lower())}
    pool: list[dict[str, Any]] = []
    for cand in candidates:
        # Passages were tagged at ingest per the SOP: abstract text cites 'PMID: <id>', full text cites 'PMCID: PMC<id>'.
        passages = conn.execute(
            "SELECT section, text, record_id FROM passages WHERE doc_id = ? ORDER BY source, ord", (cand["doc_id"],)
        ).fetchall()
        for passage in passages:
            sents = split_biomedical_sentences(passage["text"])
            for i, sent in enumerate(sents):
                s_tokens = set(re.findall(r"[a-z0-9]{3,}", sent.lower()))
                overlap = (len(query_terms & s_tokens) / len(query_terms)) if query_terms else 0.0
                if overlap <= 0.0:
                    continue
                pool.append({
                    "record_id": passage["record_id"],
                    "excerpt": sent,  # verbatim substring of the stored passage
                    "premise": _window(sents, i),
                    "overlap": overlap,
                    "direction": extract_atomic_nugget(sent)["effect_direction"],
                })
    pool.sort(key=lambda x: (-x["overlap"], x["record_id"], x["excerpt"]))
    keep = [p for p in pool if p["overlap"] >= 0.15]
    if len(keep) < MIN_POOL:
        keep = pool[:MIN_POOL]
    pool = keep[:MAX_POOL]
    if not pool:
        return {"sentences": [], "references": [], "conflicts": []}
    relevance = backend.rerank(query, [p["excerpt"] for p in pool])  # cross-encoder: (query, sentence)
    for item, score in zip(pool, relevance):
        item["relevance"] = float(score)
    evidence_pool = sorted(pool, key=lambda x: (-x["relevance"], -x["overlap"], x["record_id"], x["excerpt"]))

    sentences: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    seen_directions: set[str] = set()
    used: set[tuple[str, str]] = set()
    words = 0

    def add(item: dict[str, Any], text: str) -> None:
        nonlocal words
        ref_id = str(len(references) + 1)
        used.add((item["record_id"], item["excerpt"]))
        seen_directions.add(item["direction"])
        words += len(text.split()) + 1  # +1 for the inline [n] marker
        sentences.append({"text": text, "reference_ids": [ref_id]})
        references.append({"reference_id": ref_id, "ref_excerpt": item["excerpt"], "record_id": item["record_id"]})

    for item in evidence_pool:
        excerpt = item["excerpt"]
        if (item["record_id"], excerpt) in used:
            continue
        if len(sentences) >= 2 and item["direction"] in seen_directions and len(evidence_pool) > 3:
            if any(e["direction"] not in seen_directions for e in evidence_pool):
                continue
        text = clean_prose(excerpt)
        if item["relevance"] < MIN_RELEVANCE:
            break  # evidence_pool is sorted by relevance: nothing after this point answers the question
        if not text or words + len(text.split()) + 1 > MAX_BODY_WORDS:
            continue
        if backend.verify_entailment(premise=item["premise"], hypothesis=text) < entailment_threshold:
            continue
        add(item, text)

    conflicts = _conflict_stage(backend, sentences, references, evidence_pool, used, conflict_threshold, add, lambda: words)
    return {"sentences": sentences, "references": references, "conflicts": conflicts}


def _conflict_stage(
    backend: OfflineLLMBackend,
    sentences: list[dict[str, Any]],
    references: list[dict[str, Any]],
    evidence_pool: list[dict[str, Any]],
    used: set[tuple[str, str]],
    threshold: float,
    add: Any,
    current_words: Any,
) -> list[dict[str, Any]]:
    """
    1. Report contradictions among the selected sentences (pairwise NLI, both directions).
    2. If a selected sentence is contradicted by an unselected passage from a DIFFERENT source, add the strongest such
       passage (one at most, word budget permitting) so the answer shows both sides.
    """
    conflicts: list[dict[str, Any]] = []

    def pair_conflicts() -> None:
        pairs = [(i, j) for i in range(len(sentences)) for j in range(i + 1, len(sentences))]
        probs = backend.nli_probs_batch([(sentences[i]["text"], sentences[j]["text"]) for i, j in pairs]
                                        + [(sentences[j]["text"], sentences[i]["text"]) for i, j in pairs])
        for k, (i, j) in enumerate(pairs):
            p = max(probs[k]["contradiction"], probs[k + len(pairs)]["contradiction"])
            if p >= threshold:
                conflicts.append({"a": references[i]["reference_id"], "b": references[j]["reference_id"], "p_contradiction": round(p, 4)})

    if len(sentences) >= 2:
        pair_conflicts()
    rest = [e for e in evidence_pool if (e["record_id"], e["excerpt"]) not in used and e["relevance"] >= MIN_RELEVANCE][:CONFLICT_CANDIDATES]
    if rest and sentences and not conflicts:
        best: tuple[float, int, dict[str, Any]] | None = None
        for i, sel in enumerate(sentences):
            other = [e for e in rest if e["record_id"] != references[i]["record_id"]]
            if not other:
                continue
            for e, probs in zip(other, backend.nli_probs_batch([(sel["text"], clean_prose(e["excerpt"])) for e in other])):
                if probs["contradiction"] >= threshold and (best is None or probs["contradiction"] > best[0]):
                    best = (probs["contradiction"], i, e)
        if best is not None:
            p, i, item = best
            text = clean_prose(item["excerpt"])
            if text and current_words() + len(text.split()) + 1 <= MAX_BODY_WORDS:
                add(item, text)
                conflicts.append({"a": references[i]["reference_id"], "b": references[-1]["reference_id"], "p_contradiction": round(p, 4)})
    return conflicts


def run_task199(
    db_path: str | Path,
    queries_path: str | Path,
    output_path: str | Path,
    team_id: str | None = None,
    submission_id: str | None = None,
) -> int:
    llm = load_offline_llm()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    queries = list(read_records(queries_path, task_id=199))

    def _generate() -> Any:
        for q in queries:
            qid = str(q["info_need_id"])
            qtext = str(q["info_need"])
            syn = synthesize_grounded_response(conn, qtext, llm=llm)
            team, sub = resolve_metadata(q, team_id, submission_id)
            yield build_task199_record(team, sub, qid, qtext, syn["sentences"], syn["references"])

    written = write_records(output_path, _generate(), task_id=199)
    conn.close()
    logger.info("Task 199 wrote %d grounded syntheses to %s", written, output_path)
    return written
