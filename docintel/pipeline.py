"""One call that runs the whole pipeline on a file: read (text layer or OCR), classify, extract, check, summarise."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from docintel import classify as C
from docintel import extract as X
from docintel import summarize as SM
from docintel.config import LOW_CONFIDENCE
from docintel.ingest import ReadResult, read_document


@dataclass
class Processed:
    read: ReadResult
    doc_type: str
    type_confidence: float
    type_probabilities: dict
    fields: list[X.Field]
    issues: list[str]
    entities: dict
    summary: str
    key_sentences: list[str]
    seconds: float
    notes: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> list[str]:
        out = [f.name for f in self.fields if f.value not in (None, "", []) and f.confidence < LOW_CONFIDENCE]
        out += [f.name for f in self.fields if f.value in (None, "", [])]
        return out

    def field_dict(self) -> dict:
        return {f.name: f.value for f in self.fields}


def process(data: bytes, filename: str, doc_type: str | None = None) -> Processed:
    t0 = time.perf_counter()
    r = read_document(data, filename)
    text = r.text
    if doc_type:
        dt, conf, probs = doc_type, 1.0, {doc_type: 1.0}
    else:
        dt, conf, probs = C.classify(text)
    line_conf = {ln.text: ln.confidence for p in r.pages if p.source == "ocr" for ln in p.lines}
    fields, issues = X.extract(dt, text, line_conf)
    summary = SM.structured(dt, {f.name: f.value for f in fields})
    return Processed(r, dt, conf, probs, fields, issues, X.entities(text), summary, SM.extractive(text),
                     time.perf_counter() - t0, list(r.notes))
