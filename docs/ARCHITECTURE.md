# Architecture

```
 upload (PDF / image)
        │
        ▼
 ingest.read_document ──► text layer? ── yes ──► pypdf text
        │                      │
        │                      no ──► render page (pypdfium2) ──► RapidOCR ──► lines rebuilt from boxes
        ▼
 classify.classify  (char 3-5 gram TF-IDF + logistic regression, "other" below 0.45)
        ▼
 extract.extract    (labelled patterns per type, line items, checks → Field(name, value, confidence, source line))
        ▼
 summarize          (structured one-liner + extractive sentences)
        ▼
 pipeline.Processed (needs_review = any field < 0.75, any required field missing, or any failed check)
        ▼
 store.save  ──► SQLite: documents, fields, line_items, corrections, history, docs_fts (FTS5)
        ▼
 Streamlit app / FastAPI / CLI
```

## Confidence

Each field starts from a base confidence set by how it was found (`docintel/extract.py`):

| How it was found | Base |
|---|---|
| A label and its value (`Invoice number: INV-1`, `Total due: ...`) | 0.90 to 0.97 |
| A contract title or a letter's sender, taken from a fixed place | 0.85 |
| Position only (the letterhead's first line is the seller or merchant) | 0.70, so it always goes to review |

For OCR'd documents the base is scaled by the OCR engine's own confidence for the line the value came from:
`min(base, base * (0.5 + 0.5 * ocr_line_confidence) + 0.02)`. A failed arithmetic check drops the fields involved to 0.6.
The review threshold (0.75, `docintel/config.py`) was chosen so that on the sample set every wrong field went to review
while most correct fields did not; it is a trade-off and can be changed.

## Database

| Table | Holds |
|---|---|
| `documents` | file name, SHA-256 (unique, for duplicate detection), type and type confidence, pages, OCR used, OCR confidence, status (`processed`, `needs_review`, `reviewed`), summary, full text, issues, time |
| `fields` | one row per field: value as JSON, confidence, source line, `corrected` flag |
| `line_items` | invoice rows with a check flag (quantity × unit price = amount) |
| `corrections` | old value, new value, reviewer, time |
| `history` | processed, duplicate, corrected, reviewed events |
| `docs_fts` | FTS5 virtual table (porter stemming) for search; ranked with `bm25`, snippets with `snippet()` |

CHECK constraints keep confidences between 0 and 1 and statuses to the three allowed values.

## Why these choices

- **RapidOCR** instead of Tesseract: a pip install with bundled ONNX models, so it runs the same on a laptop, in CI and on
  Streamlit Cloud with no system package and no API key.
- **Rules plus confidence** instead of a large model: fast on CPU, explainable (every field shows the line it came from),
  and honest about uncertainty. The review queue covers what the rules miss.
- **Character n-grams** for classification: OCR drops spaces and swaps letters; word features break, character features
  degrade gently.
- **SQLite FTS5**: full-text search with stemming and ranking with no extra service.
- **In-memory database per dashboard visitor**: public demo uploads are never visible to anyone else and disappear with the session.
