"""REST API (FastAPI). Each process call returns the result; storage is the server's database (DOCINTEL_DB)."""

from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from docintel import pipeline, store
from docintel.config import DB_URL
from docintel.ingest import DocumentError

app = FastAPI(title="DocIntel API", version="1.0.0",
              description="Local OCR, document classification, field extraction, search and review. No external AI services.")
_eng = None


def eng():
    global _eng
    if _eng is None:
        _eng = store.make_engine(DB_URL)
    return _eng


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents")
async def upload(file: UploadFile = File(...), doc_type: str | None = Query(None)):
    data = await file.read()
    try:
        p = pipeline.process(data, file.filename or "upload", doc_type)
    except DocumentError as e:
        store.log(eng(), "rejected", str(e), filename=file.filename)
        raise HTTPException(422, str(e)) from e
    doc_id, new = store.save(eng(), p)
    return {"id": doc_id, "new": new, "doc_type": p.doc_type, "type_confidence": round(p.type_confidence, 3),
            "summary": p.summary, "fields": [f.as_dict() for f in p.fields], "issues": p.issues,
            "needs_review": p.needs_review, "ocr_used": p.read.ocr_used, "entities": p.entities}


@app.get("/documents")
def list_documents():
    return store.documents(eng()).to_dict("records")


@app.get("/documents/{doc_id}/fields")
def get_fields(doc_id: int):
    f = store.fields(eng(), doc_id)
    if f.empty:
        raise HTTPException(404, f"No document {doc_id}")
    return f.to_dict("records")


@app.put("/documents/{doc_id}/fields/{name}")
def correct(doc_id: int, name: str, value: str, reviewer: str = "api"):
    try:
        store.correct(eng(), doc_id, name, value, reviewer)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    return {"ok": True}


@app.get("/search")
def search(q: str = Query(..., min_length=2)):
    return store.search(eng(), q).to_dict("records")
