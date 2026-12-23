# DocIntel: AI Document Intelligence

![tests](https://github.com/ELKHOMS/ai-document-intelligence/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)

Upload a PDF or a photo of a document and DocIntel reads it (with **local, free OCR** when there is no text layer),
decides what kind of document it is, pulls out the important fields with a **confidence score for each one**, checks
that the numbers add up, writes a short summary, and stores everything in a searchable database. Anything it is unsure
about goes to a **review queue** where a person corrects it, and every correction is kept in an audit trail. Results
export to CSV and Excel.

**Live demo:** https://elkhoms-docintel.streamlit.app

![Process a document](docs/screenshots/01_process.jpg)

## What it handles

| Document type | Fields extracted |
|---|---|
| **Invoice** | number, invoice date, due date, seller, buyer, subtotal, tax, total, currency, line items (description, quantity, unit price, amount) |
| **Receipt** | merchant, date, total, currency, payment method |
| **Purchase order** | PO number, order date, delivery date, supplier, buyer, total, currency |
| **Contract** | title, both parties, effective date, term in months, notice period, monthly fee and currency, governing law, auto-renewal, signatories |
| **Letter** | sender, recipient, date |

Anything that does not look like one of these is labelled **other** and still gets OCR, a summary and full-text search.

Input: PDF (text or scanned, up to 30 pages), PNG, JPG, TIF, BMP, WEBP; 20 MB per file.

## How well it works

Every sample document was generated from a template, so its correct answer is known. `python -m docintel evaluate`
(and the Accuracy tab) runs the whole pipeline on all 60 and compares.

| Measure | Result |
|---|---|
| Documents | 60 (43 text PDFs, 17 scanned images with rotation, blur and noise) |
| Document type correct | 100% |
| Fields correct, text PDFs | 100% |
| Fields correct, scans (OCR) | 95.2% |
| OCR character error rate on scans | 5.5% |
| Wrong fields that were sent to review | **5 of 5** |
| Correct fields accepted without review | 92% |
| Time per document (CPU) | about 0.26 s |

The fields that went wrong were all on scans: OCR merged two words in a company name ("Harbor Coffeeroasters"), and
dropped a decimal point in a receipt total. In each case a confidence check or a failed sum sent the document to review.

**Read these numbers with care.** The samples are synthetic and come from the same five layouts the classifier was
trained on (different content, different random seed). Real invoices from other companies have layouts this rule-based
extractor has never seen and will score lower. That is why every field has a confidence score and the review queue exists:
the system is built to **tell you when it is unsure**, not to be perfect.

## Features

| Area | What it does |
|---|---|
| Reading | PDF text layer via `pypdf`; scanned PDF pages rendered with `pypdfium2` and OCR'd; images OCR'd with **RapidOCR** (ONNX, runs on CPU, no internet, no API key). Lines are rebuilt from OCR boxes in reading order. |
| Classification | Character n-gram TF-IDF + logistic regression. Character n-grams survive OCR damage. Trained on a separate synthetic set where half the copies are deliberately "OCR-damaged". Below 45% confidence the document is labelled `other`. |
| Extraction | Label-based patterns that tolerate OCR mistakes (`Pald by`, `Invoicenumber`, `l`/`1`, `O`/`0`, `|` read as `/`), dates in four formats (`2025-03-14`, `14/03/2025`, `14 March 2025`, `March 14, 2025`), amounts in `1,234.50` and `1.234,50` styles, four currencies (EUR, USD, GBP, EGP, by code or symbol), line-item tables. Fields found by position rather than a label (the seller's name at the top) get a lower confidence. |
| Checks | Line items × quantity, line items add up to the subtotal, subtotal + tax = total, due date after the invoice date. A failed check lowers the confidence of the fields involved. |
| Summaries | A one-line summary built from the extracted fields, plus an extractive summary (whole sentences copied from the document, ranked by TF-IDF) for contracts, letters and unknown documents. Nothing is invented. |
| Review | Fields below 75% confidence, missing fields and failed checks put the document in the review queue. Corrections are saved with the old value, new value, reviewer and time; the document becomes `reviewed`. |
| Search | SQLite FTS5 with stemming and BM25 ranking over file name, type, summary and full text, with highlighted snippets. |
| History | Every upload, duplicate (detected by SHA-256), correction and approval is logged. |
| Export | Documents, fields, line items and corrections to CSV or a multi-sheet Excel file. |
| API | FastAPI: upload, list, fields, correct a field, search, health. |
| CLI | `process`, `search`, `list`, `export`, `evaluate`, `make-samples`. |

## Screenshots

| | |
|---|---|
| ![Review queue](docs/screenshots/02_review_queue.jpg) | ![Search](docs/screenshots/03_search.jpg) |
| ![Documents and history](docs/screenshots/04_documents_history.jpg) | ![Export](docs/screenshots/05_export.jpg) |

## Data

**All sample documents are synthetic.** The companies, people, addresses, VAT IDs and IBANs are invented by
`docintel/generate.py` (seed 7); the scans are those same documents rendered to images with random rotation, blur
and noise. They are not real documents and contain no real personal data. `data/samples/truth.json` holds the correct
answer for each file. Regenerate them with `python -m docintel make-samples`.

The classifier is trained at start-up (about a second) on a different synthetic set (seed 99) and is never scored on its
own training documents.

## Install and run

```bash
git clone https://github.com/ELKHOMS/ai-document-intelligence.git
cd ai-document-intelligence
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py                         # dashboard on http://localhost:8501
uvicorn docintel.api:app --reload            # API docs on http://localhost:8000/docs

python -m docintel process data/samples/invoice_000.jpg data/samples/contract_000.pdf
python -m docintel search "termination notice"
python -m docintel export --out exports/
python -m docintel evaluate
```

The first OCR call loads the RapidOCR models (bundled with the package, about 15 MB). On Linux without a desktop,
OpenCV needs `libgl1` and `libglib2.0-0` (listed in `packages.txt` for Streamlit Cloud).

Configuration is by environment variable:

| Variable | Default | Meaning |
|---|---|---|
| `DOCINTEL_DB` | `sqlite:///data/docintel.db` | Database for the CLI and API. The dashboard uses a private in-memory database per visitor. |

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

16 tests cover: number, date and amount parsing; OCR-tolerant labels; line items with OCR separators; the invoice
checks; extraction of every template's ground truth; the classifier on OCR-damaged text and empty input; text PDF,
image and **image-only PDF** going through the right reader; clear errors for empty, unsupported and broken files;
duplicate detection, corrections with audit trail, approval, full-text search with stemming, CSV/Excel export; and the
REST API. CI on GitHub Actions also runs the full accuracy check on all 60 samples, OCR included.

## Project layout

```
docintel/
  ingest.py      read PDFs and images, OCR when there is no text layer
  classify.py    document type (char n-gram TF-IDF + logistic regression)
  extract.py     fields, line items, checks, confidence
  summarize.py   structured and extractive summaries
  pipeline.py    one call: read -> classify -> extract -> summarize
  store.py       SQLite schema, FTS5 search, corrections, history, export
  evaluate.py    accuracy against ground truth, character error rate
  generate.py    synthetic sample documents and scans
  api.py, cli.py
app.py           Streamlit dashboard
```

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

Python 3.11+, RapidOCR (ONNX Runtime), pypdf, pypdfium2, scikit-learn, pandas, SQLAlchemy + SQLite (FTS5), FastAPI,
Streamlit, openpyxl, reportlab (sample generation), pytest, ruff, GitHub Actions.

## Limitations

- Rule-based extraction works best on layouts with labels ("Invoice number:", "Total"). A table without headers or
  a layout with values far from their labels will produce missing fields, which then go to review.
- English text only. RapidOCR's default models read Latin and Chinese characters; Arabic would need a different OCR model.
- Handwriting is not supported. Low-resolution phone photos give a high character error rate.
- Accuracy above is measured on synthetic documents and is an upper bound for real ones.
- The dashboard keeps each visitor's uploads in memory for that session only; nothing is shared or kept.

## Roadmap

- A layout-aware model (for example LayoutLM-style token classification) trained on public datasets such as SROIE or CORD.
- Arabic OCR model and right-to-left handling.
- Learn from corrections: use reviewed fields as training data for per-supplier templates.
- Table detection for line items without separators.

## License

MIT. Sample documents are synthetic and released with the code.
