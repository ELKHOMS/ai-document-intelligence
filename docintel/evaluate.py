"""Accuracy against the ground truth of the sample documents: classification, every field, line items, OCR character
error rate, and whether the confidence scores send the wrong values to review."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from docintel import pipeline
from docintel.config import LOW_CONFIDENCE, SAMPLES_DIR


def norm(v):
    if isinstance(v, str):
        return " ".join(v.casefold().replace(",", " ").split())
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, list):
        return [norm(x) for x in v]
    return v


def same(pred, truth) -> bool:
    if isinstance(truth, (int, float)) and not isinstance(truth, bool) and isinstance(pred, (int, float)) and not isinstance(pred, bool):
        return abs(float(pred) - float(truth)) < 0.011
    return norm(pred) == norm(truth)


def cer(pred: str, truth: str) -> float:
    """Character error rate: Levenshtein distance / length of the truth (whitespace collapsed).
    Row-by-row dynamic programming, vectorised with numpy: the insertion chain inside a row is a running minimum."""
    a, b = " ".join(pred.split()), " ".join(truth.split())
    if not b:
        return 0.0 if not a else 1.0
    bb = np.array([ord(ch) for ch in b])
    j = np.arange(len(b) + 1)
    prev = j.copy()
    for i, ch in enumerate(a, 1):
        base = np.empty_like(prev)
        base[0] = i
        base[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (bb != ord(ch)))  # deletion, substitution
        prev = np.minimum.accumulate(base - j) + j  # insertions
    return float(prev[-1] / len(b))


def run(samples: Path = SAMPLES_DIR, limit: int | None = None) -> dict:
    truth = json.loads((samples / "truth.json").read_text())
    names = sorted(truth)[:limit] if limit else sorted(truth)
    doc_rows, field_rows = [], []
    for name in names:
        t = truth[name]
        p = pipeline.process((samples / name).read_bytes(), name)
        scanned = p.read.ocr_used
        doc_rows.append({"file": name, "true_type": t["doc_type"], "predicted": p.doc_type, "correct": p.doc_type == t["doc_type"],
                         "scanned": scanned, "seconds": p.seconds, "cer": cer(p.read.text, t["text"]) if scanned else 0.0})
        if p.doc_type != t["doc_type"]:
            continue
        pred = {f.name: f for f in p.fields}
        for k, tv in t["fields"].items():
            f = pred.get(k)
            if k == "line_items":
                rows = f.value if f else []
                ok = len(rows) == len(tv) and all(same(r["amount"], x["amount"]) and same(r["quantity"], x["quantity"]) for r, x in zip(rows, tv, strict=False))
                field_rows.append({"file": name, "doc_type": t["doc_type"], "field": k, "correct": ok, "scanned": scanned,
                                   "confidence": f.confidence if f else 0.0, "found": bool(rows)})
                continue
            v = f.value if f else None
            field_rows.append({"file": name, "doc_type": t["doc_type"], "field": k, "correct": same(v, tv), "scanned": scanned,
                               "confidence": f.confidence if f else 0.0, "found": v not in (None, "", [])})
    docs, fields = pd.DataFrame(doc_rows), pd.DataFrame(field_rows)
    fields["flagged"] = (fields["confidence"] < LOW_CONFIDENCE) | ~fields["found"]
    wrong = fields[~fields["correct"]]
    summary = {
        "documents": len(docs), "scanned": int(docs["scanned"].sum()),
        "classification_accuracy": docs["correct"].mean(),
        "classification_accuracy_scanned": docs.loc[docs["scanned"], "correct"].mean() if docs["scanned"].any() else None,
        "field_accuracy": fields["correct"].mean(),
        "field_accuracy_text_pdf": fields.loc[~fields["scanned"], "correct"].mean(),
        "field_accuracy_scanned": fields.loc[fields["scanned"], "correct"].mean() if fields["scanned"].any() else None,
        "mean_cer_scanned": docs.loc[docs["scanned"], "cer"].mean() if docs["scanned"].any() else None,
        "wrong_fields": len(wrong), "wrong_fields_flagged_for_review": int(wrong["flagged"].sum()),
        "correct_fields_auto_accepted": float((~fields.loc[fields["correct"], "flagged"]).mean()),
        "seconds_per_document": docs["seconds"].mean(),
    }
    by_field = fields.groupby(["doc_type", "field"]).agg(accuracy=("correct", "mean"), n=("correct", "size")).reset_index()
    return {"summary": summary, "documents": docs, "fields": fields, "by_field": by_field}
