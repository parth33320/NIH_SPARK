"""
Score Task 67 against the OFFICIAL sample rows using a real vocab.sqlite (run after scripts/build_vocab_index.py).
    python -m scripts.eval_task1_sample [--index-dir DIR] [--sample FILE] [--explain VARIABLE_NAME ...] [--top N]

The first line says which model backend scored the candidates (SPARK_MODEL_BACKEND=mock|real; mock is a hashing stand-in,
so its numbers say nothing about the real models). Per row: does our target set equal the official one (exact-set match,
which is what scoring rewards), is the official code anywhere in the lexical candidates (recall of the retrieval stage),
and what we would submit. Rows whose official vocabulary is absent from the index are reported as not evaluable.

--explain NAME prints, for that sample variable, the top N re-scored candidates with every score component, and where the
official code sits at each stage: present in the index? matched by the AND query / the OR query, at which bm25 rank?
inside the candidate pool? its own score next to the winner's. Diagnostics only: nothing here changes the mapper.
The sample is 13 rows: a sanity check, not a benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from common.index_paths import VOCAB_DB_NAME
from common.local_llm import OfflineModelSuite, load_offline_llm, resolve_model_config
from common.vocab_index import Candidate, VocabIndex, query_tokens
from dbgap.task67_vocab import (
    CANDIDATES_PER_VOCAB, EXACT_THRESHOLD, PREFERRED, RELATED_THRESHOLD, normalize_variable_indexed, score_candidates,
    variable_query,
)

DEFAULT_SAMPLE = Path.home() / "Downloads" / "nih_spark_data" / "dbGaP_task1_sample_submission.jsonl.txt"
_KEYS = {"SNOMED_CT": "SNOMED_CT_targets", "LOINC": "LOINC_targets", "RxNorm": "RxNorm_targets", "UMLS": "UMLS_targets"}
DEEP_K = 5000  # how far down the bm25 list to look for an official code that missed the candidate pool


def _codes(targets: dict) -> dict[str, set[str]]:
    return {v: {t.split("|")[0].strip() for t in targets.get(k, [])} for v, k in _KEYS.items() if targets.get(k)}


def describe_backend(suite: OfflineModelSuite) -> str:
    """One line naming the backend and, for the real one, the exact models and where they were loaded from."""
    cfg = resolve_model_config()
    env = os.environ.get("SPARK_MODEL_BACKEND", "(unset)")
    kind = type(suite).__name__
    if kind == "LocalModelSuite":
        return (f"backend=real ({kind}) SPARK_MODEL_BACKEND={env} models_dir={Path(cfg.models_dir).resolve()} "
                f"embedder={suite.embedder.name} reranker={suite.reranker_name}")  # type: ignore[attr-defined]
    return (f"backend=mock ({kind}) SPARK_MODEL_BACKEND={env}: deterministic hashing stand-in, NOT the real models; "
            "set SPARK_MODEL_BACKEND=real for meaningful scores")


def _fts_rank(vocab: VocabIndex, vocab_name: str, match: str, code: str, limit: int) -> tuple[int | None, int]:
    """(1-based bm25 rank of `code` for this FTS match, number of concepts matched), searching `limit` term rows."""
    rows = vocab._run(vocab_name, match, limit)
    order: list[str] = []
    for c, _ in rows:  # one row per matching term; keep each concept's best term
        if c not in order:
            order.append(c)
    return (order.index(code) + 1 if code in order else None), len(order)


def explain(row: dict, vocab: VocabIndex, suite: OfflineModelSuite, top: int) -> None:
    sv, gold = row["source_variable"], _codes(row["mapping_targets"])
    var = {"phv": sv["variable_accession"], "name": sv["variable_name"], "description": sv["variable_description"]}
    query, domain, prior, _ = variable_query(var)
    toks = query_tokens(query)[:12]
    and_match = " AND ".join(f'"{t}"' for t in toks[:6])
    or_match = " OR ".join(f'"{t}"' for t in toks)
    print(f"\n=== {sv['variable_name']} ({row['metadata']['mapping_id']}) ===")
    print(f"raw:   {(var['name'] + ' ' + var['description']).strip()!r}")
    print(f"query: {query!r}  (cleaned: what retrieval and the scorers see)")
    print(f"routed domain={domain} prior vocabulary={prior}; FTS tokens={toks}")
    print(f"  AND stage (first 6 tokens): {and_match}")
    print(f"  OR stage (all tokens):      {or_match}")
    for vname, codes in gold.items():
        if not vocab.has(vname):
            print(f"official {vname} {sorted(codes)}: vocabulary not in this index, not evaluable")
            continue
        pool = vocab.search(query, vname, CANDIDATES_PER_VOCAB)
        scored = score_candidates(pool, query, suite, prior)
        print(f"\n{vname}: {len(pool)} lexical candidates re-scored; final = min(1, 0.55*rerank + 0.30*dense + 0.15*lex + prior)"
              f"  [exact>={EXACT_THRESHOLD}, related>={RELATED_THRESHOLD}]")
        # true cross-encoder logits (before the sigmoid) when the backend exposes them; the mock has none
        logits_fn = getattr(suite, "rerank_logits", None)
        logits = logits_fn(query, [c.text() for _, c, _ in scored[:top]]) if logits_fn else [float("nan")] * len(scored[:top])
        print(f"  {'#':>2}  {'code':<10} {'final':>6} {'logit':>7} {'rerank':>6} {'dense':>6} {'lex':>5} {'prior':>5}  name")
        for i, ((s, c, p), lg) in enumerate(zip(scored[:top], logits), start=1):
            mark = "*" if c.code in codes else " "
            print(f" {mark}{i:>2}  {c.code:<10} {s:6.3f} {lg:7.2f} {p['rerank']:6.3f} {p['dense']:6.3f} {p['lex']:5.2f} "
                  f"{p['prior']:5.2f}  {c.name}")
        for code in sorted(codes):
            print(f"\n  official {vname} {code}:")
            concept = vocab.concept(vname, code)
            if concept is None:
                print("    NOT IN THE INDEX (inactive / deprecated / filtered at build time): cannot be retrieved")
                continue
            terms = [r["term"] for r in vocab.conn.execute("SELECT term FROM terms WHERE vocab = ? AND code = ?", (vname, code))]
            gold_toks = {t for term in terms for t in query_tokens(term)}
            print(f"    in index as {concept.name!r} ({len(terms)} search terms)")
            print(f"    query tokens found in its terms: {sorted(set(toks) & gold_toks) or 'none'}; "
                  f"missing: {sorted(set(toks) - gold_toks)}")
            a_rank, a_n = _fts_rank(vocab, vname, and_match, code, CANDIDATES_PER_VOCAB * 6)
            o_rank, o_n = _fts_rank(vocab, vname, or_match, code, DEEP_K * 6)
            print(f"    AND stage: {a_n} concepts matched; official rank {a_rank or '-'}"
                  f"{' (AND alone fills the pool, OR stage skipped)' if a_n >= CANDIDATES_PER_VOCAB else ''}")
            print(f"    OR stage:  {o_n} concepts matched (first {DEEP_K * 6} term rows); official bm25 rank {o_rank or 'not found'}")
            pos = next((i for i, (_, c, _) in enumerate(scored, start=1) if c.code == code), None)
            if pos is not None:
                s, _, p = scored[pos - 1]
                w_s, w_c, w_p = scored[0]
                print(f"    in the candidate pool: re-scored rank {pos} of {len(scored)}, final {s:.3f} vs winner {w_c.code} {w_s:.3f}")
                for k in ("rerank", "dense", "lex"):
                    print(f"      {k:<6} official {p[k]:.3f}  winner {w_p[k]:.3f}  diff {p[k] - w_p[k]:+.3f}")
            else:
                # Score it anyway, with the lexical score it would have had relative to the pool's best hit.
                deep = {c.code: c for c in vocab.search(query, vname, DEEP_K)}
                cand = deep.get(code) or Candidate(vname, code, concept.name, concept.tag, concept.units, 0.0, terms[:12])
                (s, _, p), = score_candidates([cand], query, suite, prior)
                w = f"{scored[0][1].code} {scored[0][0]:.3f}" if scored else "none"
                print(f"    NOT in the {CANDIDATES_PER_VOCAB}-candidate pool, so the models never saw it. Scored alone it would get "
                      f"final {s:.3f} (rerank {p['rerank']:.3f}, dense {p['dense']:.3f}, lex {p['lex']:.2f}) vs winner {w}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", type=Path, default=None)
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    ap.add_argument("--explain", action="append", default=[], metavar="VARIABLE_NAME", help="diagnose one sample variable (repeatable)")
    ap.add_argument("--top", type=int, default=10, help="candidates shown per --explain (default 10)")
    args = ap.parse_args(argv)
    db = (args.index_dir or Path(os.environ.get("SPARK_INDEX_DIR") or Path(__file__).resolve().parent.parent / "index")) / VOCAB_DB_NAME
    vocab = VocabIndex(db)
    try:
        return _run(args, db, vocab)
    finally:
        vocab.close()  # an open handle would lock vocab.sqlite (Windows) after the run


def _run(args: argparse.Namespace, db: Path, vocab: VocabIndex) -> int:
    suite = load_offline_llm()
    print(describe_backend(suite))
    print(f"vocab index: {db} vocabularies={vocab.available()}")
    rows = [json.loads(x) for x in args.sample.read_text(encoding="utf-8").splitlines() if x.strip()]
    exact = retrieved = evaluable = 0
    for r in rows:
        sv, gold = r["source_variable"], _codes(r["mapping_targets"])
        var = {"phv": sv["variable_accession"], "name": sv["variable_name"], "description": sv["variable_description"]}
        got = normalize_variable_indexed(var, vocab, suite)
        mine = {v: {t.split("|")[0].strip() for t in ts} for v, ts in got["targets"].items()}
        missing_vocab = sorted(v for v in gold if not vocab.has(v))
        if missing_vocab:
            print(f"N/A  {sv['variable_name']:<14} gold={gold} needs {missing_vocab} (not in this index) ours={mine or 'ONT_NONE'}")
            continue
        evaluable += 1
        pool = {v: {c.code for c in vocab.search(variable_query(var)[0], v, CANDIDATES_PER_VOCAB)} for v in gold}
        in_pool = all(codes <= pool.get(v, set()) for v, codes in gold.items()) if gold else True
        ok = mine == gold
        exact += ok
        retrieved += in_pool
        print(f"{'OK  ' if ok else 'MISS'} {sv['variable_name']:<14} gold={gold or 'ONT_NONE'} ours={mine or 'ONT_NONE'} "
              f"type={got['mapping_type'] or '-'} conf={got['confidence']} in_candidates={in_pool}")
    print(f"\n{evaluable}/{len(rows)} rows evaluable with {vocab.available()}: exact-set match {exact}/{evaluable}; "
          f"official code inside the lexical candidates {retrieved}/{evaluable}")
    wanted = {re.sub(r"\s+", "", n).upper() for n in args.explain}
    for r in rows:
        if r["source_variable"]["variable_name"].upper() in wanted:
            explain(r, vocab, suite, args.top)
            wanted.discard(r["source_variable"]["variable_name"].upper())
    for name in sorted(wanted):
        print(f"\n--explain {name}: no such variable_name in {args.sample.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
