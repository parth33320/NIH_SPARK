from __future__ import annotations

import math
from typing import Mapping, Sequence


def compute_mrr(
    rankings: Mapping[str, Sequence[str]],
    ground_truth: Mapping[str, set[str] | Sequence[str]],
    k: int | None = None,
) -> float:
    """Mean Reciprocal Rank (optionally @k, e.g., MRR@5 for Task 166)."""
    if not ground_truth:
        return 0.0
    total_rr = 0.0
    for qid, gold_items in ground_truth.items():
        gold_set = set(gold_items)
        if not gold_set:
            continue
        preds = rankings.get(qid, ())
        if k is not None:
            preds = preds[:k]
        rr = 0.0
        for idx, doc_id in enumerate(preds, start=1):
            if doc_id in gold_set:
                rr = 1.0 / idx
                break
        total_rr += rr
    return total_rr / len(ground_truth)


def compute_maa(
    predictions: Mapping[str, str | None],
    ground_truth: Mapping[str, str | set[str]],
) -> float:
    """Mean Assignment Accuracy (Task 67 semantic variable normalization)."""
    if not ground_truth:
        return 0.0
    correct = 0
    for var_id, gold in ground_truth.items():
        pred = predictions.get(var_id)
        if pred is None:
            continue
        if isinstance(gold, set):
            if pred in gold:
                correct += 1
        elif pred == gold:
            correct += 1
    return correct / len(ground_truth)


def compute_ndcg(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    k: int | None = None,
) -> float:
    """Normalized Discounted Cumulative Gain (Task 100 cohort feasibility)."""
    if not qrels:
        return 0.0
    total_ndcg = 0.0
    for qid, rel_map in qrels.items():
        preds = list(rankings.get(qid, ()))
        if k is not None:
            preds = preds[:k]

        dcg = 0.0
        for idx, doc_id in enumerate(preds, start=1):
            rel = rel_map.get(doc_id, 0.0)
            if rel > 0.0:
                dcg += (2.0**rel - 1.0) / math.log2(idx + 1)

        ideal_rels = sorted((r for r in rel_map.values() if r > 0.0), reverse=True)
        if k is not None:
            ideal_rels = ideal_rels[:k]
        idcg = sum((2.0**rel - 1.0) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))

        if idcg == 0.0:
            total_ndcg += 1.0 if len(preds) == 0 else 0.0
        else:
            total_ndcg += dcg / idcg

    return total_ndcg / len(qrels)


def compute_task2_quality_stub(
    predictions: Sequence[dict[str, object]],
    references: Sequence[dict[str, object]],
) -> dict[str, float]:
    """Stub scorer for Task 199 (GNF1, GNP, CCA) pending Dec 30, 2026 official schema."""
    if not references:
        return {"gnf1": 0.0, "gnp": 0.0, "cca": 0.0, "quality_score": 0.0}

    ref_by_id = {str(r.get("id", idx)): r for idx, r in enumerate(references)}
    precision_scores: list[float] = []
    f1_scores: list[float] = []

    for idx, pred in enumerate(predictions):
        pid = str(pred.get("id", idx))
        ref = ref_by_id.get(pid, {})
        pred_sents = pred.get("sentences", [])
        pred_refs = set(pred.get("references", []))  # type: ignore[arg-type]
        gold_refs = set(ref.get("references", []))  # type: ignore[arg-type]

        if not pred_sents:
            precision_scores.append(1.0 if not gold_refs else 0.0)
            f1_scores.append(1.0 if not gold_refs else 0.0)
            continue

        if not pred_refs and not gold_refs:
            gnp = 1.0
            gnf1 = 1.0
        elif not pred_refs or not gold_refs:
            gnp = 0.0
            gnf1 = 0.0
        else:
            overlap = len(pred_refs & gold_refs)
            gnp = overlap / len(pred_refs)
            gnr = overlap / len(gold_refs)
            gnf1 = (2 * gnp * gnr / (gnp + gnr)) if (gnp + gnr) > 0 else 0.0

        precision_scores.append(gnp)
        f1_scores.append(gnf1)

    mean_gnp = sum(precision_scores) / len(references)
    mean_gnf1 = sum(f1_scores) / len(references)
    cca_stub = mean_gnf1
    return {
        "gnf1": round(mean_gnf1, 6),
        "gnp": round(mean_gnp, 6),
        "cca": round(cca_stub, 6),
        "quality_score": round((mean_gnf1 + mean_gnp + cca_stub) / 3.0, 6),
    }
