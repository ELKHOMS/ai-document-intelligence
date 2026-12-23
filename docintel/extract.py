"""Field extraction with patterns that tolerate OCR mistakes (missing spaces, stray separators), checks that
cross-validate the numbers, and a confidence score per field so uncertain values go to human review."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date

from dateutil import parser as dparser

CUR = r"(?:EUR|USD|EGP|GBP|€|\$|£)"
NUM = r"\d{1,3}(?:[,.\s]?\d{3})*(?:[.,]\d{2})"
CUR_MAP = {"€": "EUR", "$": "USD", "£": "GBP"}
S = r"\s*"  # OCR often drops spaces, so every gap is optional


@dataclass
class Field:
    name: str
    value: object
    confidence: float
    source: str = ""  # the text the value came from

    def as_dict(self):
        return asdict(self)


def to_number(s: str) -> float | None:
    s = s.strip().replace(" ", "")
    if re.fullmatch(r"\d{1,3}(,\d{3})*(\.\d{2})?|\d+(\.\d{2})?", s):
        return float(s.replace(",", ""))
    if re.fullmatch(r"\d{1,3}(\.\d{3})*(,\d{2})?|\d+(,\d{2})?", s):  # 1.234,50 style
        return float(s.replace(".", "").replace(",", "."))
    return None


def find_amount(text: str) -> tuple[str | None, float | None]:
    m = re.search(rf"({CUR}){S}({NUM})|({NUM}){S}({CUR})", text)
    if not m:
        m2 = re.search(rf"({NUM})", text)
        return None, to_number(m2.group(1)) if m2 else None
    cur = m.group(1) or m.group(4)
    num = m.group(2) or m.group(3)
    return CUR_MAP.get(cur, cur), to_number(num)


MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE_RX = re.compile(rf"(\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{4}}|\d{{1,2}}{S}(?:{MONTHS}){S}\d{{4}}|(?:{MONTHS}){S}\d{{1,2}},?{S}\d{{4}})", re.I)


def parse_date(s: str) -> date | None:
    s = re.sub(rf"(\d)({MONTHS})", r"\1 \2", s, flags=re.I)
    s = re.sub(rf"({MONTHS})(\d)", r"\1 \2", s, flags=re.I)
    try:
        return dparser.parse(s, dayfirst="/" in s, fuzzy=False).date()
    except (ValueError, OverflowError):
        return None


def find_dates(text: str) -> list[date]:
    return [d for d in (parse_date(m.group(1)) for m in DATE_RX.finditer(text)) if d]


def fix_spacing(name: str) -> str:
    """'PeterNovak' -> 'Peter Novak' (OCR often drops the space between words)."""
    name = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", name.strip())
    return re.sub(r"\s+", " ", name).strip(" .,:;")


OCR_CONFUSABLE = {"i": "[il1]", "l": "[il1]", "o": "[o0]", "0": "[o0]"}


def _label_rx(label: str) -> str:
    """A label pattern that survives typical OCR slips: dropped spaces and i/l/1, o/0 confusions."""
    words = []
    for w in label.split():
        words.append("".join(OCR_CONFUSABLE.get(ch.lower(), re.escape(ch)) for ch in w))
    return S.join(words)


def labeled(text: str, labels: list[str], value_rx: str = r"(.+)") -> tuple[str | None, str]:
    for lab in labels:
        rx = _label_rx(lab)
        m = re.search(rf"{rx}{S}[:#.\-]?{S}{value_rx}", text, re.I)
        if m:
            return m.group(1).strip(), m.group(0)
    return None, ""


def line_confidence(src: str, line_conf: dict[str, float]) -> float:
    """OCR confidence of the line a value came from (1.0 for a PDF text layer)."""
    for line, c in line_conf.items():
        if src and (src[:25] in line or line[:25] in src):
            return c
    return 1.0 if not line_conf else min(line_conf.values() or [1.0])


def _f(name, value, conf, src="", line_conf=None) -> Field:
    if value in (None, "", []):
        return Field(name, None, 0.0, "")
    oc = line_confidence(src, line_conf or {})
    return Field(name, value, round(min(conf, conf * (0.5 + 0.5 * oc) + 0.02), 3), src[:120])


# ---------------- invoice ----------------

SEP = r"\s*[|/]?\s*"  # OCR often reads the table's '|' as '/' or drops it
ROW_RX = re.compile(rf"^(?P<desc>[A-Za-z].*?){SEP}(?P<qty>\d{{1,4}}){SEP}{CUR}?{S}(?P<unit>{NUM}){SEP}{CUR}?{S}(?P<amt>{NUM}){S}$")


def line_items(lines: list[str]) -> list[dict]:
    rows = []
    for ln in lines:
        ln = ln.strip()
        if re.match(r"(sub\s*total|total|vat|tax|balance|amount\s*due|payment)", ln, re.I):
            continue  # summary lines, not items
        m = ROW_RX.match(ln)
        if not m:
            continue
        q, u, a = int(m.group("qty")), to_number(m.group("unit")), to_number(m.group("amt"))
        if u is None or a is None:
            continue
        rows.append({"description": m.group("desc").strip(" |/,"), "quantity": q, "unit_price": u, "amount": a,
                     "check_ok": abs(q * u - a) < 0.02})
    return rows


def invoice(text: str, line_conf: dict) -> tuple[list[Field], list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    issues = []
    num, src = labeled(text, ["Invoice number", "Invoice No", "Invoice #"], r"([A-Z]{2,4}-?\d{4}-?\d{2,6}|[A-Z0-9][A-Z0-9\-/]{3,})")
    f = [_f("invoice_number", num, 0.97, src, line_conf)]
    for key, labs in (("invoice_date", ["Invoice date", "Date of issue"]), ("due_date", ["Due date", "Payment due"])):
        raw, src = labeled(text, labs)
        d = find_dates(raw or "")
        f.append(_f(key, d[0].isoformat() if d else None, 0.95, src, line_conf))
    seller = lines[0].title() if lines else None
    # the seller is taken from the letterhead (first line): a layout guess, so it always goes to review
    f.append(_f("seller", fix_spacing(seller) if seller else None, 0.7, lines[0] if lines else "", line_conf))
    buyer, src = None, ""
    for k, ln in enumerate(lines):
        if re.match(rf"Bill{S}to", ln, re.I):
            rest = re.sub(rf"Bill{S}to{S}:?", "", ln, flags=re.I).strip()
            buyer = rest or (lines[k + 1] if k + 1 < len(lines) else None)
            src = ln if rest else (lines[k + 1] if k + 1 < len(lines) else "")
            break
    f.append(_f("buyer", fix_spacing(buyer) if buyer else None, 0.9, src, line_conf))
    amounts = {}
    for key, labs in (("subtotal", ["Subtotal", "Net amount"]), ("tax", ["VAT", "Tax"]), ("total", ["Total due", "Total", "Amount due"])):
        raw, src = labeled(text, labs, r"(?:\(\d{1,2}%\))?" + S + r"[:]?" + S + rf"({CUR}?{S}{NUM}{S}{CUR}?)")
        cur, val = find_amount(raw or "")
        amounts[key] = (val, cur, src)
    cur = next((c for _, c, _ in amounts.values() if c), None)
    items = line_items(lines)
    sub, tax, tot = (amounts[k][0] for k in ("subtotal", "tax", "total"))
    conf = {"subtotal": 0.95, "tax": 0.95, "total": 0.95}
    if items and sub is not None and abs(sum(r["amount"] for r in items) - sub) > 0.02:
        issues.append(f"Line items add up to {sum(r['amount'] for r in items):,.2f}, not the subtotal {sub:,.2f}.")
        conf["subtotal"] = 0.6
    if None not in (sub, tax, tot) and abs(sub + tax - tot) > 0.02:
        issues.append(f"Subtotal {sub:,.2f} + tax {tax:,.2f} does not equal the total {tot:,.2f}.")
        conf["total"] = conf["tax"] = 0.6
    if any(not r["check_ok"] for r in items):
        issues.append("At least one line's quantity × unit price does not match its amount.")
    for k in ("subtotal", "tax", "total"):
        f.append(_f(k, amounts[k][0], conf[k], amounts[k][2], line_conf))
    f.append(_f("currency", cur, 0.95, amounts["total"][2], line_conf))
    f.append(Field("line_items", items, 0.95 if items and all(r["check_ok"] for r in items) else (0.6 if items else 0.0)))
    dd = {x.name: x.value for x in f}
    if dd.get("invoice_date") and dd.get("due_date") and dd["due_date"] < dd["invoice_date"]:
        issues.append("The due date is before the invoice date.")
    return f, issues


def receipt(text: str, line_conf: dict) -> tuple[list[Field], list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    d = find_dates(text)
    raw, src = labeled(text, ["TOTAL", "Amount paid", "Total"], rf"({CUR}?{S}{NUM}{S}{CUR}?)")
    cur, tot = find_amount(raw or "")
    pay, psrc = labeled(text, ["Paid by", "Payment method", "Payment"], r"([A-Za-z ]{3,20})")
    return [_f("merchant", fix_spacing(lines[0]) if lines else None, 0.7, lines[0] if lines else "", line_conf),
            _f("date", d[0].isoformat() if d else None, 0.9, "", line_conf),
            _f("total", tot, 0.93, src, line_conf), _f("currency", cur, 0.93, src, line_conf),
            _f("payment_method", fix_spacing(pay).capitalize() if pay else None, 0.9, psrc, line_conf)], []


def purchase_order(text: str, line_conf: dict) -> tuple[list[Field], list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    num, src = labeled(text, ["PO number", "PO No", "Order number"], r"(PO-?\d{3,8}|[A-Z0-9\-]{4,})")
    out = [_f("po_number", num, 0.97, src, line_conf),
           _f("buyer", fix_spacing(lines[0]) if lines else None, 0.7, lines[0] if lines else "", line_conf)]
    for key, labs in (("order_date", ["Order date", "Date"]), ("delivery_date", ["Requested delivery", "Delivery date"])):
        raw, src = labeled(text, labs)
        d = find_dates(raw or "")
        out.append(_f(key, d[0].isoformat() if d else None, 0.95, src, line_conf))
    sup, src = labeled(text, ["Supplier", "Vendor"], r"([^\n]+)")
    out.append(_f("supplier", fix_spacing(sup) if sup else None, 0.9, src, line_conf))
    raw, src = labeled(text, ["Order total", "Total"], rf"({CUR}?{S}{NUM}{S}{CUR}?)")
    cur, tot = find_amount(raw or "")
    out += [_f("total", tot, 0.93, src, line_conf), _f("currency", cur, 0.93, src, line_conf)]
    return out, []


TITLE_WORDS = ["SERVICE", "CONSULTING", "SUPPLY", "SOFTWARE", "LICENCE", "LICENSE", "AGREEMENT", "CONTRACT"]
CLAUSES = {"termination": r"terminat", "confidentiality": r"confidential", "limitation of liability": r"liab",
           "governing law": r"governed\s*by|governing\s*law", "automatic renewal": r"renews?\s*automatically",
           "payment terms": r"shall\s*pay|payment"}


def contract(text: str, line_conf: dict) -> tuple[list[Field], list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    flat = re.sub(r"\s*\n\s*", " ", text)
    title = lines[0] if lines else None
    if title and " " not in title.strip():
        for w in TITLE_WORDS:
            title = title.replace(w, f" {w} ")
    title = re.sub(r"\s+", " ", title).strip().title() if title else None
    out = [_f("title", title, 0.85, lines[0] if lines else "", line_conf)]
    m = re.search(rf"between{S}(.+?){S}\(the{S}[\"“]?\w+[\"”]?\){S}and{S}(.+?){S}\(the", flat, re.I)
    out += [_f("party_a", fix_spacing(m.group(1)) if m else None, 0.9, m.group(0) if m else "", line_conf),
            _f("party_b", fix_spacing(m.group(2)) if m else None, 0.9, m.group(0) if m else "", line_conf)]
    m = re.search(rf"entered{S}into{S}on{S}(.+?)\(", flat, re.I)
    d = find_dates(m.group(1)) if m else []
    if not d:
        d = find_dates(flat)
    out.append(_f("effective_date", d[0].isoformat() if d else None, 0.9 if m else 0.6, m.group(0) if m else "", line_conf))
    m = re.search(rf"continues{S}for{S}(\d+){S}months", flat, re.I)
    out.append(_f("term_months", int(m.group(1)) if m else None, 0.92, m.group(0) if m else "", line_conf))
    m = re.search(rf"with{S}(\d+){S}days", flat, re.I)
    out.append(_f("notice_days", int(m.group(1)) if m else None, 0.92, m.group(0) if m else "", line_conf))
    m = re.search(rf"pay{S}({CUR}?{S}{NUM}{S}{CUR}?){S}per{S}month", flat, re.I)
    cur, fee = find_amount(m.group(1)) if m else (None, None)
    out += [_f("monthly_fee", fee, 0.92, m.group(0) if m else "", line_conf),
            _f("currency", cur, 0.92, m.group(0) if m else "", line_conf)]
    m = re.search(rf"governed{S}by{S}(.+?)\.", flat, re.I)
    law = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.group(1)).strip() if m else None
    out.append(_f("governing_law", law, 0.9, m.group(0) if m else "", line_conf))
    renew = bool(re.search(CLAUSES["automatic renewal"], flat, re.I))
    out.append(Field("auto_renewal", renew, 0.85))
    signers = [fix_spacing(x) for x in re.findall(rf"Signed{S}for{S}the{S}\w+{S}:{S}([A-Za-z\- ]+)", text, re.I)]
    out.append(Field("signatories", signers, 0.85 if len(signers) == 2 else (0.6 if signers else 0.0)))
    found = [c for c, rx in CLAUSES.items() if re.search(rx, flat, re.I)]
    out.append(Field("clauses_found", found, 0.9))
    issues = []
    if not signers:
        issues.append("No signature block was found.")
    return out, issues


def letter(text: str, line_conf: dict) -> tuple[list[Field], list[str]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    d = find_dates(text)
    m = re.search(rf"Dear{S}([^,\n]+)", text)
    sender = None
    for k, ln in enumerate(lines):
        if re.match(rf"(Kind{S}regards|Yours{S}sincerely|Best{S}regards|Sincerely)", ln, re.I) and k + 1 < len(lines):
            sender = lines[k + 1]
    return [_f("date", d[0].isoformat() if d else None, 0.9, "", line_conf),
            _f("recipient", fix_spacing(m.group(1)) if m else None, 0.9, m.group(0) if m else "", line_conf),
            _f("sender", fix_spacing(sender) if sender else None, 0.85, sender or "", line_conf)], []


EXTRACTORS = {"invoice": invoice, "receipt": receipt, "purchase_order": purchase_order, "contract": contract, "letter": letter}

ENTITY_RX = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "iban": r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b",
    "vat_id": r"VAT\s*ID\s*:?\s*([A-Z]{2}\d{8,12})",
    "phone": r"(?:Tel|Phone)\.?\s*:?\s*([+\d][\d \-]{6,})",
}


def entities(text: str) -> dict:
    out = {}
    for k, rx in ENTITY_RX.items():
        found = re.findall(rx, text)
        if found:
            out[k] = sorted({f.strip() for f in found})
    out["dates"] = sorted({d.isoformat() for d in find_dates(text)})
    out["amounts"] = sorted({f"{CUR_MAP.get(c, c)} {to_number(n):,.2f}" for c, n in re.findall(rf"({CUR}){S}({NUM})", text)
                             if to_number(n) is not None})
    return out


def extract(doc_type: str, text: str, line_conf: dict | None = None) -> tuple[list[Field], list[str]]:
    fn = EXTRACTORS.get(doc_type)
    if fn is None:
        return [], [f"No field template for document type '{doc_type}'; only general entities were extracted."]
    return fn(text, line_conf or {})
