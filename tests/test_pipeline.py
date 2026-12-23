import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from docintel import generate, pipeline, store
from docintel.config import SAMPLES_DIR
from docintel.ingest import DocumentError, read_document

TRUTH = json.loads((SAMPLES_DIR / "truth.json").read_text())


def test_text_pdf_and_scan_both_work():
    pdf = next(n for n in TRUTH if n.startswith("invoice") and n.endswith(".pdf"))
    scan = next(n for n in TRUTH if n.startswith("invoice") and n.endswith(".jpg"))
    for name, ocr in ((pdf, False), (scan, True)):
        p = pipeline.process((SAMPLES_DIR / name).read_bytes(), name)
        assert p.read.ocr_used is ocr
        assert p.doc_type == "invoice"
        f = p.field_dict()
        t = TRUTH[name]["fields"]
        assert f["invoice_number"] == t["invoice_number"] and f["total"] == pytest.approx(t["total"])
        assert len(f["line_items"]) == len(t["line_items"])


def test_scanned_pdf_page_goes_to_ocr():
    """A PDF that holds only an image (no text layer) must be OCR'd."""
    scan = next(n for n in TRUTH if n.startswith("receipt") and n.endswith(".jpg"))
    img = Image.open(SAMPLES_DIR / scan).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PDF")
    r = read_document(buf.getvalue(), "scanned.pdf")
    assert r.file_type == "pdf" and r.ocr_used and "TOTAL" in r.text.upper()
    assert any("OCR" in n for n in r.notes)


def test_rejections_have_clear_messages():
    with pytest.raises(DocumentError, match="empty"):
        read_document(b"", "a.pdf")
    with pytest.raises(DocumentError, match="Unsupported"):
        read_document(b"hello", "notes.txt")
    with pytest.raises(DocumentError, match="could not be opened"):
        read_document(b"\x89PNG broken", "x.png")


def test_store_review_search_export(tmp_path):
    eng = store.make_engine()
    names = [n for n in TRUTH if n.endswith(".pdf")][:6]
    ids = [store.save(eng, pipeline.process((SAMPLES_DIR / n).read_bytes(), n))[0] for n in names]
    again, new = store.save(eng, pipeline.process((SAMPLES_DIR / names[0]).read_bytes(), names[0]))
    assert again == ids[0] and not new  # duplicates are not stored twice
    docs = store.documents(eng)
    assert len(docs) == 6 and set(docs["status"]) <= {"processed", "needs_review"}
    store.correct(eng, ids[0], docs.set_index("id").loc[ids[0], "doc_type"] == "contract" and "title" or next(
        iter(store.fields(eng, ids[0])["name"])), "Corrected value", "tester")
    f = store.fields(eng, ids[0])
    assert f["corrected"].sum() == 1 and f.loc[f["corrected"] == 1, "confidence"].iloc[0] == 1.0
    c = store.corrections(eng)
    assert len(c) == 1 and c.loc[0, "corrected_by"] == "tester" and c.loc[0, "old_value"] != c.loc[0, "new_value"]
    store.mark_reviewed(eng, ids[0])
    assert store.documents(eng).set_index("id").loc[ids[0], "status"] == "reviewed"
    with pytest.raises(KeyError):
        store.correct(eng, ids[0], "no_such_field", 1)
    hits = store.search(eng, "invoices")  # stemming: finds 'invoice'
    assert len(hits) >= 1 and "[" in hits.loc[0, "snippet"]
    assert store.search(eng, "  ").empty
    t = store.export_tables(eng)
    assert len(t["documents"]) == 6 and "summary" in t["documents"]
    x = pd.read_excel(io.BytesIO(store.excel(eng)), sheet_name=None)
    assert {"Documents", "Line items", "Corrections"} <= set(x)
    ev = set(store.history(eng)["event"])
    assert {"processed", "duplicate", "corrected", "reviewed"} <= ev


def test_api(monkeypatch, tmp_path):
    from docintel import api
    monkeypatch.setattr(api, "_eng", store.make_engine(f"sqlite:///{tmp_path / 'api.db'}"))
    c = TestClient(api.app)
    pdf = generate.to_pdf(generate.make_corpus(1, seed=77)[0])  # an invoice
    r = c.post("/documents", files={"file": ("inv.pdf", pdf, "application/pdf")}).json()
    assert r["doc_type"] == "invoice" and r["fields"]
    assert c.get(f"/documents/{r['id']}/fields").status_code == 200
    assert c.put(f"/documents/{r['id']}/fields/total", params={"value": "1.00"}).json()["ok"]
    assert len(c.get("/search", params={"q": "invoice"}).json()) == 1
    assert c.post("/documents", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 422
    assert c.get("/documents/999/fields").status_code == 404
