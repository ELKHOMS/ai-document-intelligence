"""Read a PDF or image into text. Text PDFs use their text layer; scanned pages and images go through local OCR
(RapidOCR: PaddleOCR models run with ONNX Runtime on the CPU; nothing leaves the machine)."""

from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps

from docintel.config import MAX_FILE_MB, MAX_PAGES, MIN_TEXT_CHARS_PER_PAGE

IMAGE_TYPES = {"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"}


class DocumentError(ValueError):
    """A file that cannot be processed, with a message a person can act on."""


@dataclass
class Line:
    text: str
    confidence: float
    box: tuple[float, float, float, float] | None = None  # x0, y0, x1, y1 in page pixels


@dataclass
class Page:
    number: int
    source: str  # "text-layer" or "ocr"
    lines: list[Line]

    @property
    def text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)

    @property
    def mean_confidence(self) -> float:
        return float(np.mean([ln.confidence for ln in self.lines])) if self.lines else 0.0


@dataclass
class ReadResult:
    filename: str
    file_type: str
    sha256: str
    pages: list[Page]
    seconds: float
    notes: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    @property
    def ocr_used(self) -> bool:
        return any(p.source == "ocr" for p in self.pages)

    @property
    def ocr_confidence(self) -> float | None:
        o = [p.mean_confidence for p in self.pages if p.source == "ocr"]
        return float(np.mean(o)) if o else None


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def group_lines(boxes: list, scores: list[float], texts: list[str]) -> list[Line]:
    """Turn OCR word boxes into reading-order lines: boxes whose vertical centres are close form one line."""
    items = []
    for b, s, t in zip(boxes, scores, texts, strict=True):
        xs, ys = [p[0] for p in b], [p[1] for p in b]
        items.append((min(xs), min(ys), max(xs), max(ys), float(s), t))
    items.sort(key=lambda r: ((r[1] + r[3]) / 2, r[0]))
    lines, cur = [], []
    for it in items:
        if cur:
            cy = np.mean([(c[1] + c[3]) / 2 for c in cur])
            h = np.mean([c[3] - c[1] for c in cur])
            if abs((it[1] + it[3]) / 2 - cy) > 0.5 * h:
                lines.append(cur)
                cur = []
        cur.append(it)
    if cur:
        lines.append(cur)
    out = []
    for ln in lines:
        ln.sort(key=lambda r: r[0])
        out.append(Line(" ".join(r[5] for r in ln), float(np.mean([r[4] for r in ln])),
                        (min(r[0] for r in ln), min(r[1] for r in ln), max(r[2] for r in ln), max(r[3] for r in ln))))
    return out


def ocr_image(img: Image.Image) -> list[Line]:
    img = ImageOps.exif_transpose(img).convert("L")
    if img.width < 1000:  # small photos read better when enlarged
        f = 1000 / img.width
        img = img.resize((int(img.width * f), int(img.height * f)), Image.BICUBIC)
    img = ImageOps.autocontrast(img, cutoff=1)
    res, _ = _engine()(np.asarray(img.convert("RGB")))
    if not res:
        return []
    boxes, texts, scores = zip(*[(r[0], r[1], float(r[2])) for r in res], strict=True)
    return group_lines(list(boxes), list(scores), list(texts))


def _pdf_pages(data: bytes, notes: list[str]) -> list[Page]:
    import pypdf
    import pypdfium2 as pdfium
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError("The PDF is password-protected. Remove the password and upload it again.")
        n = len(reader.pages)
    except pypdf.errors.PdfReadError as e:
        raise DocumentError(f"The PDF could not be read ({e}). It may be damaged.") from e
    if n > MAX_PAGES:
        raise DocumentError(f"The PDF has {n} pages; the limit is {MAX_PAGES}. Split it and upload the parts.")
    pdf = None
    pages = []
    for k, p in enumerate(reader.pages):
        txt = (p.extract_text() or "").strip()
        if len(txt) >= MIN_TEXT_CHARS_PER_PAGE:
            pages.append(Page(k + 1, "text-layer", [Line(t.strip(), 1.0) for t in txt.splitlines() if t.strip()]))
            continue
        pdf = pdf or pdfium.PdfDocument(data)
        img = pdf[k].render(scale=200 / 72).to_pil()
        pages.append(Page(k + 1, "ocr", ocr_image(img)))
        notes.append(f"Page {k + 1} had no text layer and was read with OCR.")
    return pages


def read_document(data: bytes, filename: str) -> ReadResult:
    t0 = time.perf_counter()
    if not data:
        raise DocumentError("The file is empty.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise DocumentError(f"The file is larger than {MAX_FILE_MB} MB.")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    notes: list[str] = []
    if data[:5] == b"%PDF-":
        ftype, pages = "pdf", _pdf_pages(data, notes)
    elif ext in IMAGE_TYPES or data[:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1", b"\xff\xd8\xff\xdb"):
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception as e:
            raise DocumentError("The image could not be opened. Use PNG, JPG, TIFF, BMP or WebP.") from e
        frames = getattr(img, "n_frames", 1)
        pages = []
        for k in range(min(frames, MAX_PAGES)):
            img.seek(k)
            pages.append(Page(k + 1, "ocr", ocr_image(img.copy())))
        ftype = "image"
        if pages and pages[0].mean_confidence < 0.8:
            notes.append("OCR confidence is low; check the extracted fields carefully.")
    else:
        raise DocumentError(f"Unsupported file type '{ext or 'unknown'}'. Upload a PDF or an image (PNG, JPG, TIFF).")
    if not any(p.lines for p in pages):
        notes.append("No text was found. The document may be blank or the scan too faint.")
    return ReadResult(filename, ftype, hashlib.sha256(data).hexdigest(), pages, time.perf_counter() - t0, notes)
