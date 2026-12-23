"""DocIntel dashboard: streamlit run app.py"""

from __future__ import annotations

import io
import json
import warnings

import pandas as pd
import streamlit as st
from PIL import Image

from docintel import evaluate, pipeline, store
from docintel.config import LOW_CONFIDENCE, SAMPLES_DIR
from docintel.ingest import DocumentError

warnings.simplefilter("ignore")
st.set_page_config(page_title="DocIntel", page_icon="📄", layout="wide")

SAMPLES = sorted(p.name for p in SAMPLES_DIR.iterdir() if p.suffix in (".pdf", ".jpg", ".png"))
PRELOAD = [s for s in SAMPLES if s.endswith(("_000.pdf", "_001.pdf", "_000.jpg", "_001.jpg", "_002.pdf"))][:10]


def session_db():
    """Each visitor gets a private in-memory database: uploads are never shown to anyone else and vanish with the session."""
    if "eng" not in st.session_state:
        eng = store.make_engine("sqlite://")
        with st.spinner("Loading a few sample documents..."):
            for name in PRELOAD:
                store.save(eng, pipeline.process((SAMPLES_DIR / name).read_bytes(), name))
        st.session_state.eng = eng
    return st.session_state.eng


@st.cache_data(show_spinner="Scoring every sample document against its ground truth (about 20 seconds)...")
def accuracy():
    r = evaluate.run()
    return r["summary"], r["by_field"], r["documents"], r["fields"]


def preview(data: bytes, name: str):
    try:
        if data[:5] == b"%PDF-":
            import pypdfium2 as pdfium
            return pdfium.PdfDocument(data)[0].render(scale=1.2).to_pil()
        return Image.open(io.BytesIO(data))
    except Exception:
        return None


def show_result(p, doc_id: int, new: bool):
    a, b = st.columns([2, 3])
    img = preview(st.session_state.get("last_bytes", b""), p.read.filename)
    if img is not None:
        a.image(img, caption=p.read.filename, use_container_width=True)
    with b:
        c = st.columns(4)
        c[0].metric("Type", p.doc_type.replace("_", " "), f"{p.type_confidence:.0%} sure", delta_color="off")
        c[1].metric("Read with", "OCR" if p.read.ocr_used else "text layer")
        c[2].metric("OCR confidence", f"{p.read.ocr_confidence:.0%}" if p.read.ocr_confidence else "–")
        c[3].metric("Time", f"{p.seconds:.1f} s")
        st.success(p.summary)
        for note in p.notes:
            st.info(note)
        for issue in p.issues:
            st.warning(issue)
        def show(v):
            if isinstance(v, (list, dict, bool)):
                return json.dumps(v, default=str)
            if isinstance(v, float):
                return f"{v:,.2f}"
            return "" if v is None else str(v)

        rows = [{"field": f.name, "value": show(f.value),
                 "confidence": f.confidence, "check": "review" if (f.confidence < LOW_CONFIDENCE or f.value in (None, "", [])) else "ok"}
                for f in p.fields if f.name != "line_items"]
        st.dataframe(pd.DataFrame(rows).style.format({"confidence": "{:.0%}"}).map(
            lambda v: "background-color: #fde2e1" if v == "review" else "", subset=["check"]), hide_index=True, use_container_width=True)
        items = next((f.value for f in p.fields if f.name == "line_items"), None)
        if items:
            st.markdown("**Line items** (each row checked: quantity × unit price = amount)")
            st.dataframe(pd.DataFrame(items), hide_index=True, use_container_width=True)
    with st.expander("Key sentences, entities and full text"):
        for s_ in p.key_sentences:
            st.write(f"- {s_}")
        st.json(p.entities)
        st.text(p.read.text)
    st.caption(f"Stored as document #{doc_id}" + ("" if new else " (this exact file was already stored; the existing record was kept)."))


st.title("📄 DocIntel: document intelligence")
st.info("Reads PDFs and images with **local OCR** (RapidOCR, runs on this server's CPU; no external AI service), classifies "
        "them, extracts fields with confidence scores and sends uncertain values to review. The sample documents are "
        "**synthetic** (invented companies and people). Your uploads stay in your browser session only. "
        "Extraction is not perfect: always review flagged fields.", icon="ℹ️")
eng = session_db()

tabs = st.tabs(["Process", "Review queue", "Search", "Documents & history", "Export", "Accuracy", "How it works"])

with tabs[0]:
    left, right = st.columns(2)
    up = left.file_uploader("Upload a PDF or image", type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"])
    sample = right.selectbox("…or try a sample document", ["(none)"] + SAMPLES, index=SAMPLES.index("invoice_000.jpg") + 1 if "invoice_000.jpg" in SAMPLES else 0)
    force = st.selectbox("Document type", ["detect automatically", "invoice", "receipt", "purchase_order", "contract", "letter"])
    data, name = (up.getvalue(), up.name) if up else ((SAMPLES_DIR / sample).read_bytes(), sample) if sample != "(none)" else (None, None)
    if data:
        st.session_state.last_bytes = data
        try:
            p = pipeline.process(data, name, None if force.startswith("detect") else force)
            doc_id, new = store.save(eng, p)
            show_result(p, doc_id, new)
        except DocumentError as e:
            store.log(eng, "rejected", str(e), filename=name)
            st.error(str(e))

with tabs[1]:
    docs = store.documents(eng)
    queue = docs[docs["status"] == "needs_review"]
    st.markdown(f"**{len(queue)} document(s) waiting for review.** Fields below {LOW_CONFIDENCE:.0%} confidence, missing fields and "
                "failed checks send a document here.")
    if not queue.empty:
        did = st.selectbox("Document", queue["id"], format_func=lambda i: f"#{i} {docs.set_index('id').loc[i, 'filename']}")
        f = store.fields(eng, did)
        f["value"] = f["value"].map(lambda v: json.dumps(v) if isinstance(v, (list, dict, bool)) else v)
        f["value"] = f["value"].astype(str).replace("None", "")
        edited = st.data_editor(f[["name", "value", "confidence", "corrected"]], disabled=["name", "confidence", "corrected"],
                                hide_index=True, use_container_width=True, key=f"ed{did}")
        c1, c2 = st.columns(2)
        reviewer = c1.text_input("Your name", value="reviewer")
        if c2.button("Save corrections and approve", type="primary"):
            n = 0
            for (_, old), (_, new) in zip(f.iterrows(), edited.iterrows(), strict=True):
                if str(old["value"]) != str(new["value"]):
                    val = new["value"]
                    try:
                        val = json.loads(val)
                    except (ValueError, TypeError):
                        pass
                    store.correct(eng, did, old["name"], val, reviewer)
                    n += 1
            store.mark_reviewed(eng, did, reviewer)
            st.success(f"Saved {n} correction(s) and marked document #{did} as reviewed.")
            st.rerun()
    cor = store.corrections(eng)
    if not cor.empty:
        st.markdown("**Correction log** (old and new value of every change, who made it and when)")
        st.dataframe(cor, hide_index=True, use_container_width=True)

with tabs[2]:
    q = st.text_input("Search all processed documents", value="termination notice")
    res = store.search(eng, q)
    st.caption("Full-text search with stemming and BM25 ranking (SQLite FTS5). All words must appear.")
    st.dataframe(res, hide_index=True, use_container_width=True)

with tabs[3]:
    docs = store.documents(eng)
    c = st.columns(4)
    c[0].metric("Documents", len(docs))
    c[1].metric("Read with OCR", int(docs["ocr_used"].sum()))
    c[2].metric("Waiting for review", int((docs["status"] == "needs_review").sum()))
    c[3].metric("Average time", f"{docs['seconds'].mean():.1f} s" if len(docs) else "–")
    st.dataframe(docs, hide_index=True, use_container_width=True)
    st.markdown("**Processing history**")
    st.dataframe(store.history(eng), hide_index=True, use_container_width=True)

with tabs[4]:
    t = store.export_tables(eng)
    st.dataframe(t["documents"], hide_index=True, use_container_width=True)
    c = st.columns(3)
    c[0].download_button("Documents (CSV)", t["documents"].to_csv(index=False).encode(), "documents.csv", "text/csv")
    c[1].download_button("Line items (CSV)", t["line_items"].to_csv(index=False).encode(), "line_items.csv", "text/csv")
    c[2].download_button("Everything (Excel)", store.excel(eng), "documents.xlsx")

with tabs[5]:
    st.markdown("Every sample document has a known answer (it was generated). This tab runs the full pipeline on all of them "
                "and compares.")
    if st.button("Run the accuracy check") or "acc" in st.session_state:
        st.session_state.acc = True
        s, by_field, d, fl = accuracy()
        c = st.columns(4)
        c[0].metric("Type correct", f"{s['classification_accuracy']:.0%}", f"{s['documents']} documents", delta_color="off")
        c[1].metric("Fields correct, text PDFs", f"{s['field_accuracy_text_pdf']:.1%}")
        c[2].metric("Fields correct, scans (OCR)", f"{s['field_accuracy_scanned']:.1%}")
        c[3].metric("OCR character error rate", f"{s['mean_cer_scanned']:.1%}")
        st.write(f"Wrong fields sent to review: **{s['wrong_fields_flagged_for_review']} of {s['wrong_fields']}**. "
                 f"Correct fields accepted without review: **{s['correct_fields_auto_accepted']:.0%}**.")
        st.dataframe(by_field.style.format({"accuracy": "{:.0%}"}), hide_index=True, use_container_width=True)
        st.markdown("**Fields that came out wrong**")
        st.dataframe(fl[~fl["correct"]], hide_index=True, use_container_width=True)
        st.caption("These are synthetic documents from the same templates the classifier was trained on (with different "
                   "content). Real documents with unfamiliar layouts will score lower; that is what the review queue is for.")

with tabs[6]:
    st.markdown("""
1. **Read.** PDFs: the text layer is used when a page has one; pages without text are rendered and read with OCR.
   Images: OCR (RapidOCR: PaddleOCR detection and recognition models on ONNX Runtime, CPU only). Word boxes are
   grouped into lines in reading order, each with a confidence.
2. **Classify.** Character n-gram TF-IDF + logistic regression (robust to OCR slips such as missing spaces); below 45%
   certainty the type is "other".
3. **Extract.** Patterns per document type that tolerate OCR mistakes (missing spaces, `|` read as `/`, `i`/`l`/`1`).
   Invoice line items are parsed and each one is checked (quantity × unit price = amount); line items must add up to
   the subtotal, and subtotal + tax to the total.
4. **Score.** Each field's confidence combines how it was found (label vs layout guess) with the OCR confidence of its
   line. Below 75%, or missing, it goes to the review queue.
5. **Summarise.** A structured summary from the fields, plus the most central sentences copied from the text
   (extractive: nothing is invented).
6. **Store and search.** SQLite with an FTS5 full-text index, a correction log and a processing history.
""")
