"""
Task 67 against the real terminology index (vocab.sqlite): lexical top-K per vocabulary, then neural re-scoring.

NLM rules applied here: prefer SNOMED CT / LOINC / RxNorm; use a UMLS CUI only when none of them fits; submit the preferred term;
no post-coordination (every target is one existing concept); ONT_NONE (empty targets) when nothing fits. Scoring is exact match
of the core set, so a second vocabulary is added only when it is as confident as the first.

EXACT_THRESHOLD, RELATED_THRESHOLD and MULTI_MARGIN are placeholders until calibrated against the official sample rows with a
real vocab.sqlite (scripts/eval_task1_sample.py).
"""
from __future__ import annotations

import math
from typing import Any

from common.local_llm import OfflineModelSuite
from common.vocab_index import Candidate, VocabIndex
from common.vocab_sources import LOINC, RXNORM, SNOMED, UMLS
from dbgap.task67_normalize import DOMAIN_TO_VOCAB, route_semantic_type, synthesize_variable_context
from dbgap.task67_query import clean_variable_query

PREFERRED = (SNOMED, LOINC, RXNORM)
CANDIDATES_PER_VOCAB = 30
EXACT_THRESHOLD = 0.80
RELATED_THRESHOLD = 0.40
MULTI_MARGIN = 0.05
DOMAIN_PRIOR = 0.05  # small nudge toward the vocabulary that normally covers the variable's domain


def _squash(x: float) -> float:
    """Scores already in [0, 1] pass through; raw cross-encoder logits go through a sigmoid."""
    return x if 0.0 <= x <= 1.0 else 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def score_candidates(
    cands: list[Candidate], query: str, suite: OfflineModelSuite, prior_vocab: str
) -> list[tuple[float, Candidate, dict[str, float]]]:
    """
    (final, candidate, parts) best first. `parts` holds every term of the final score, for diagnostics:
    rerank_out (what suite.rerank returned: the real backend already applies a sigmoid to the logit), rerank (after _squash),
    dense (cosine), lex (normalised bm25), prior.
    final = min(1, 0.55*rerank + 0.30*dense + 0.15*lex + prior).
    """
    if not cands:
        return []
    texts = [c.text() for c in cands]
    rerank = suite.rerank(query, texts)
    q_vec = suite.embed_query([query])[0]
    d_vecs = suite.embed_documents(texts)
    scored = []
    for c, r, d in zip(cands, rerank, d_vecs):
        parts = {
            "rerank_out": float(r),
            "rerank": _squash(r),
            "dense": max(0.0, suite.cosine_similarity(q_vec, d)),
            "lex": c.lex,
            "prior": DOMAIN_PRIOR if c.vocab == prior_vocab else 0.0,
        }
        s = 0.55 * parts["rerank"] + 0.30 * parts["dense"] + 0.15 * parts["lex"] + parts["prior"]
        scored.append((min(s, 1.0), c, parts))
    scored.sort(key=lambda t: -t[0])
    return scored


def _score(cands: list[Candidate], query: str, suite: OfflineModelSuite, prior_vocab: str) -> list[tuple[float, Candidate]]:
    return [(s, c) for s, c, _ in score_candidates(cands, query, suite, prior_vocab)]


def variable_query(
    var_row: dict[str, Any], table_meta: dict[str, Any] | None = None, study_meta: dict[str, Any] | None = None
) -> tuple[str, str, str, str]:
    """
    (query text, semantic domain, prior vocabulary, synthesized context) exactly as the mapper uses them. The query is the
    CLEANED variable text (dbgap.task67_query: no variable codes, visit numbers, population qualifiers, form-label words
    or ambiguous common words); it feeds both lexical retrieval and the neural re-scoring. Routing still reads the raw row.
    """
    context = synthesize_variable_context(var_row, table_meta=table_meta, study_meta=study_meta)
    domain = route_semantic_type(var_row, context)
    query = clean_variable_query(str(var_row.get("name") or ""), str(var_row.get("description") or ""))
    return query, domain, DOMAIN_TO_VOCAB[domain], context


def normalize_variable_indexed(
    var_row: dict[str, Any],
    vocab: VocabIndex,
    suite: OfflineModelSuite,
    table_meta: dict[str, Any] | None = None,
    study_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query, domain, prior, context = variable_query(var_row, table_meta, study_meta)

    best_per_vocab: dict[str, tuple[float, Candidate]] = {}
    for v in PREFERRED:
        scored = _score(vocab.search(query, v, CANDIDATES_PER_VOCAB), query, suite, prior)
        if scored:
            best_per_vocab[v] = scored[0]
    if not best_per_vocab or max(s for s, _ in best_per_vocab.values()) < RELATED_THRESHOLD:
        scored = _score(vocab.search(query, UMLS, CANDIDATES_PER_VOCAB), query, suite, prior)  # UMLS only as a fallback
        if scored:
            best_per_vocab[UMLS] = scored[0]

    result = {
        "phv": var_row.get("phv", ""), "pht": var_row.get("pht", ""), "phs": var_row.get("phs", ""),
        "semantic_domain": domain, "target_vocabulary": prior, "mapped_code": None, "mapped_label": None,
        "confidence": 0.0, "synthesized_context": context, "mapping_type": "", "targets": {},
    }
    if not best_per_vocab:
        return result
    ranked = sorted(best_per_vocab.values(), key=lambda t: -t[0])
    top_score, top = ranked[0]
    result["confidence"] = round(top_score, 4)
    if top_score < RELATED_THRESHOLD:
        return result  # nothing fits: ONT_NONE
    chosen = [top]
    if top_score >= EXACT_THRESHOLD:
        chosen += [c for s, c in ranked[1:] if s >= EXACT_THRESHOLD and top_score - s <= MULTI_MARGIN]
    result["mapped_code"], result["mapped_label"] = f"{top.vocab}:{top.code}", top.name
    result["mapping_type"] = "exact" if top_score >= EXACT_THRESHOLD else "related"
    result["targets"] = {}
    from common.submission_schema import format_target

    for c in chosen:
        result["targets"].setdefault(c.vocab, []).append(format_target(c.code, c.name))
    return result
