"""Summaries: a structured one-paragraph summary from the extracted fields, plus an extractive summary
(the most central sentences, chosen by TF-IDF similarity). Extractive means every sentence is copied from the
document; nothing is invented."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _money(v, cur):
    return f"{cur or ''} {v:,.2f}".strip() if isinstance(v, (int, float)) else "an unknown amount"


def structured(doc_type: str, f: dict) -> str:
    g = f.get
    if doc_type == "invoice":
        n = len(g("line_items") or [])
        return (f"Invoice {g('invoice_number') or '(no number found)'} from {g('seller') or 'an unknown seller'} to "
                f"{g('buyer') or 'an unknown buyer'}, dated {g('invoice_date') or 'unknown'}, for {_money(g('total'), g('currency'))} "
                f"including {_money(g('tax'), g('currency'))} tax, due {g('due_date') or 'on an unknown date'}"
                + (f", with {n} line item{'s' if n != 1 else ''}." if n else "."))
    if doc_type == "receipt":
        return (f"Receipt from {g('merchant') or 'an unknown shop'} on {g('date') or 'an unknown date'}: "
                f"{_money(g('total'), g('currency'))}, paid by {(g('payment_method') or 'unknown method').lower()}.")
    if doc_type == "purchase_order":
        return (f"Purchase order {g('po_number') or '(no number)'} from {g('buyer') or 'unknown'} to {g('supplier') or 'unknown'}, "
                f"dated {g('order_date') or 'unknown'}, worth {_money(g('total'), g('currency'))}, delivery requested by "
                f"{g('delivery_date') or 'an unknown date'}.")
    if doc_type == "contract":
        renew = "renews automatically" if g("auto_renewal") else "does not renew automatically"
        return (f"{g('title') or 'Agreement'} between {g('party_a') or 'unknown'} and {g('party_b') or 'unknown'}, effective "
                f"{g('effective_date') or 'unknown'}, for {g('term_months') or '?'} months at {_money(g('monthly_fee'), g('currency'))} "
                f"per month. Either party can end it with {g('notice_days') or '?'} days' notice; it {renew}. "
                f"Governing law: {g('governing_law') or 'not found'}.")
    if doc_type == "letter":
        return f"Letter dated {g('date') or 'unknown'} from {g('sender') or 'unknown'} to {g('recipient') or 'unknown'}."
    return "No summary template for this document type."


def extractive(text: str, n: int = 3) -> list[str]:
    flat = re.sub(r"\s*\n\s*", " ", text)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", flat) if len(s.split()) >= 5]
    if len(sents) <= n:
        return sents
    M = TfidfVectorizer(stop_words="english").fit_transform(sents)
    centrality = np.asarray((M @ M.T).sum(axis=1)).ravel()
    keep = sorted(np.argsort(-centrality)[:n])
    return [sents[i] for i in keep]
