"""SQLite storage: documents, extracted fields, line items, corrections (audit trail), processing history and a
full-text index (FTS5, BM25 ranking) for search."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
from sqlalchemy import create_engine, text

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        sha256 TEXT NOT NULL UNIQUE,
        file_type TEXT NOT NULL CHECK (file_type IN ('pdf', 'image')),
        pages INTEGER NOT NULL CHECK (pages >= 0),
        ocr_used INTEGER NOT NULL,
        ocr_confidence REAL,
        doc_type TEXT NOT NULL,
        type_confidence REAL NOT NULL,
        summary TEXT,
        status TEXT NOT NULL CHECK (status IN ('processed', 'needs_review', 'reviewed')),
        issues TEXT,
        seconds REAL,
        text TEXT,
        created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS fields (
        doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        name TEXT NOT NULL,
        value TEXT,
        confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
        source TEXT,
        corrected INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (doc_id, name))""",
    """CREATE TABLE IF NOT EXISTS line_items (
        doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        position INTEGER NOT NULL,
        description TEXT, quantity REAL, unit_price REAL, amount REAL, check_ok INTEGER,
        PRIMARY KEY (doc_id, position))""",
    """CREATE TABLE IF NOT EXISTS corrections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        field TEXT NOT NULL, old_value TEXT, new_value TEXT, corrected_by TEXT NOT NULL, at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id INTEGER, filename TEXT, event TEXT NOT NULL, message TEXT, at TEXT NOT NULL)""",
    """CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(filename, doc_type, summary, body, tokenize = 'porter unicode61')""",
]


def make_engine(url: str = "sqlite://"):
    """`sqlite://` (the default) is a private in-memory database, used by the demo so uploads stay in one session."""
    if url == "sqlite://":
        from sqlalchemy.pool import StaticPool
        eng = create_engine(url, future=True, poolclass=StaticPool, connect_args={"check_same_thread": False})
    else:
        eng = create_engine(url, future=True)
    with eng.begin() as c:
        for s in SCHEMA:
            c.execute(text(s))
    return eng


def _now():
    return datetime.now().isoformat(timespec="seconds")


def log(eng, event: str, message: str = "", doc_id: int | None = None, filename: str | None = None):
    with eng.begin() as c:
        c.execute(text("INSERT INTO history (doc_id, filename, event, message, at) VALUES (:d, :f, :e, :m, :a)"),
                  {"d": doc_id, "f": filename, "e": event, "m": message, "a": _now()})


def find_by_hash(eng, sha256: str) -> int | None:
    with eng.connect() as c:
        r = c.execute(text("SELECT id FROM documents WHERE sha256 = :h"), {"h": sha256}).first()
    return int(r[0]) if r else None


def save(eng, p) -> tuple[int, bool]:
    """Store a processed document. Returns (id, is_new). The same file uploaded twice is stored once."""
    existing = find_by_hash(eng, p.read.sha256)
    if existing:
        log(eng, "duplicate", "Same file already processed; existing record reused.", existing, p.read.filename)
        return existing, False
    status = "needs_review" if (p.needs_review or p.issues) else "processed"
    with eng.begin() as c:
        res = c.execute(text("""INSERT INTO documents (filename, sha256, file_type, pages, ocr_used, ocr_confidence, doc_type,
                 type_confidence, summary, status, issues, seconds, text, created_at)
                 VALUES (:fn, :h, :ft, :pg, :ocr, :oc, :dt, :tc, :sm, :st, :iss, :sec, :tx, :at)"""),
                        {"fn": p.read.filename, "h": p.read.sha256, "ft": p.read.file_type, "pg": len(p.read.pages),
                         "ocr": int(p.read.ocr_used), "oc": p.read.ocr_confidence, "dt": p.doc_type, "tc": p.type_confidence,
                         "sm": p.summary, "st": status, "iss": json.dumps(p.issues), "sec": p.seconds, "tx": p.read.text, "at": _now()})
        doc_id = int(res.lastrowid)
        for f in p.fields:
            if f.name == "line_items":
                for k, r in enumerate(f.value or []):
                    c.execute(text("""INSERT INTO line_items VALUES (:d, :k, :de, :q, :u, :a, :ok)"""),
                              {"d": doc_id, "k": k + 1, "de": r["description"], "q": r["quantity"], "u": r["unit_price"],
                               "a": r["amount"], "ok": int(r["check_ok"])})
            c.execute(text("INSERT INTO fields (doc_id, name, value, confidence, source) VALUES (:d, :n, :v, :c, :s)"),
                      {"d": doc_id, "n": f.name, "v": json.dumps(f.value, default=str), "c": float(f.confidence), "s": f.source})
        c.execute(text("INSERT INTO docs_fts (rowid, filename, doc_type, summary, body) VALUES (:d, :f, :t, :s, :b)"),
                  {"d": doc_id, "f": p.read.filename, "t": p.doc_type, "s": p.summary, "b": p.read.text})
    log(eng, "processed", f"{p.doc_type}, {len(p.read.pages)} page(s), OCR {'yes' if p.read.ocr_used else 'no'}, "
        f"{p.seconds:.1f}s, {len(p.needs_review)} field(s) to review", doc_id, p.read.filename)
    return doc_id, True


def documents(eng) -> pd.DataFrame:
    with eng.connect() as c:
        return pd.read_sql(text("""SELECT id, filename, doc_type, type_confidence, file_type, pages, ocr_used,
                                   ROUND(ocr_confidence, 3) AS ocr_confidence, status, summary, seconds, created_at
                                   FROM documents ORDER BY id DESC"""), c)


def fields(eng, doc_id: int) -> pd.DataFrame:
    with eng.connect() as c:
        df = pd.read_sql(text("SELECT name, value, confidence, corrected, source FROM fields WHERE doc_id = :d"), c, params={"d": doc_id})
    df["value"] = df["value"].map(json.loads)
    return df


def line_items(eng, doc_id: int) -> pd.DataFrame:
    with eng.connect() as c:
        return pd.read_sql(text("SELECT position, description, quantity, unit_price, amount, check_ok FROM line_items WHERE doc_id = :d ORDER BY position"),
                           c, params={"d": doc_id})


def correct(eng, doc_id: int, field: str, new_value, by: str = "reviewer") -> None:
    """Save a reviewer's correction: the field becomes confidence 1.0, and the old value is kept in the audit trail."""
    with eng.begin() as c:
        row = c.execute(text("SELECT value FROM fields WHERE doc_id = :d AND name = :n"), {"d": doc_id, "n": field}).first()
        if row is None:
            raise KeyError(f"Document {doc_id} has no field '{field}'")
        new = json.dumps(new_value, default=str)
        c.execute(text("UPDATE fields SET value = :v, confidence = 1.0, corrected = 1 WHERE doc_id = :d AND name = :n"),
                  {"v": new, "d": doc_id, "n": field})
        c.execute(text("INSERT INTO corrections (doc_id, field, old_value, new_value, corrected_by, at) VALUES (:d, :f, :o, :n, :b, :a)"),
                  {"d": doc_id, "f": field, "o": row[0], "n": new, "b": by, "a": _now()})
    log(eng, "corrected", f"{field}: {row[0]} -> {new}", doc_id)


def mark_reviewed(eng, doc_id: int, by: str = "reviewer") -> None:
    with eng.begin() as c:
        n = c.execute(text("UPDATE documents SET status = 'reviewed' WHERE id = :d"), {"d": doc_id}).rowcount
    if not n:
        raise KeyError(f"No document {doc_id}")
    log(eng, "reviewed", f"approved by {by}", doc_id)


def search(eng, query: str, limit: int = 20) -> pd.DataFrame:
    """Full-text search with BM25 ranking. Words are matched with stemming ('invoices' finds 'invoice')."""
    terms = [t for t in "".join(ch if ch.isalnum() or ch in " -" else " " for ch in query).split() if t]
    if not terms:
        return pd.DataFrame(columns=["id", "filename", "doc_type", "snippet", "score"])
    q = " ".join(f'"{t}"' for t in terms)
    with eng.connect() as c:
        return pd.read_sql(text("""SELECT rowid AS id, filename, doc_type,
                 snippet(docs_fts, 3, '[', ']', ' … ', 12) AS snippet, ROUND(bm25(docs_fts), 3) AS score
                 FROM docs_fts WHERE docs_fts MATCH :q ORDER BY bm25(docs_fts) LIMIT :n"""), c, params={"q": q, "n": limit})


def history(eng, limit: int = 200) -> pd.DataFrame:
    with eng.connect() as c:
        return pd.read_sql(text("SELECT at, event, doc_id, filename, message FROM history ORDER BY id DESC LIMIT :n"), c, params={"n": limit})


def corrections(eng) -> pd.DataFrame:
    with eng.connect() as c:
        return pd.read_sql(text("SELECT * FROM corrections ORDER BY id DESC"), c)


def export_tables(eng) -> dict[str, pd.DataFrame]:
    """Wide table (one row per document, one column per field) plus line items, for CSV / Excel."""
    with eng.connect() as c:
        docs = pd.read_sql(text("SELECT id, filename, doc_type, status, summary FROM documents ORDER BY id"), c)
        f = pd.read_sql(text("SELECT doc_id, name, value FROM fields WHERE name NOT IN ('line_items')"), c)
        li = pd.read_sql(text("SELECT * FROM line_items ORDER BY doc_id, position"), c)
    f["value"] = f["value"].map(lambda v: json.loads(v) if v else None).map(lambda v: "; ".join(map(str, v)) if isinstance(v, list) else v)
    wide = f.pivot(index="doc_id", columns="name", values="value").reset_index()
    return {"documents": docs.merge(wide, left_on="id", right_on="doc_id", how="left").drop(columns=["doc_id"]),
            "line_items": li}


def excel(eng) -> bytes:
    import io
    t = export_tables(eng)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        t["documents"].to_excel(xw, sheet_name="Documents", index=False)
        t["line_items"].to_excel(xw, sheet_name="Line items", index=False)
        corrections(eng).to_excel(xw, sheet_name="Corrections", index=False)
    return buf.getvalue()
