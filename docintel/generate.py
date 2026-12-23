"""SYNTHETIC sample documents with ground truth: invoices, receipts, purchase orders, contracts and letters.

All companies, people, addresses and numbers are invented. Each document is written as a text PDF and, for some,
as a 'scanned' image (rendered page, slight rotation, blur and noise) so the OCR path is exercised. The ground truth
(type and every field) is saved next to it, so classification and extraction accuracy can be measured.
"""

from __future__ import annotations

import io
import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

COMPANIES = ["Northwind Supplies Ltd", "Bluefield Analytics GmbH", "Cedar & Stone Builders", "Orbit Logistics SARL",
             "Lumen Health Clinic", "Harbor Coffee Roasters", "Pinecrest Software Inc", "Delta Print Works",
             "Summit Office Furniture", "Riverbend Catering Co", "Atlas Engineering BV", "Nile Valley Trading"]
PEOPLE = ["Mariam Hassan", "Omar Farouk", "Laura Bennett", "Kenji Sato", "Sofia Rossi", "Daniel Okafor",
          "Nour El-Sayed", "Peter Novak", "Aisha Rahman", "Lucas Martin"]
STREETS = ["12 Garden Road", "48 Harbour Street", "7 Market Square", "230 Nile Corniche", "5 Industrial Park",
           "91 Station Avenue", "18 Mill Lane", "66 Tahrir Street"]
CITIES = ["Cairo", "Alexandria", "Berlin", "Lyon", "Rotterdam", "Manchester", "Giza", "Milan"]
PRODUCTS = [("Printer paper A4, 5 reams", 18.5), ("Toner cartridge black", 64.0), ("Office chair, ergonomic", 189.0),
            ("Data analysis consulting (hour)", 95.0), ("Network switch 24-port", 240.0), ("Coffee beans 1 kg", 22.0),
            ("Website maintenance (month)", 350.0), ("Delivery and handling", 35.0), ("USB-C dock", 79.9),
            ("Safety helmets", 14.75), ("Catering for 20 people", 410.0), ("Software licence (annual)", 1200.0)]
CURRENCIES = [("EUR", "€"), ("USD", "$"), ("EGP", "EGP "), ("GBP", "£")]
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d %B %Y", "%B %d, %Y"]
LAWS = ["the laws of England and Wales", "Egyptian law", "the laws of Germany", "the laws of the Netherlands"]


def _money(x: float, cur: tuple[str, str]) -> str:
    return f"{cur[1]}{x:,.2f}"


def _d(d: date, fmt: str) -> str:
    return d.strftime(fmt)


@dataclass
class Doc:
    doc_id: str
    doc_type: str
    lines: list[str]
    truth: dict


def invoice(rng: random.Random, i: int) -> Doc:
    seller, buyer = rng.sample(COMPANIES, 2)
    cur = rng.choice(CURRENCIES)
    fmt = rng.choice(DATE_FORMATS)
    d0 = date(2025, 1, 1) + timedelta(days=rng.randint(0, 330))
    due = d0 + timedelta(days=rng.choice([14, 30, 45, 60]))
    items = rng.sample(PRODUCTS, rng.randint(2, 5))
    rows, sub = [], 0.0
    for name, price in items:
        q = rng.randint(1, 12)
        amt = round(q * price, 2)
        sub += amt
        rows.append({"description": name, "quantity": q, "unit_price": price, "amount": amt})
    rate = rng.choice([0.0, 0.05, 0.14, 0.19, 0.20])
    tax = round(sub * rate, 2)
    total = round(sub + tax, 2)
    num = f"INV-{d0.year}-{rng.randint(100, 9999):04d}"
    lines = [seller.upper(), rng.choice(STREETS) + ", " + rng.choice(CITIES), f"VAT ID: EU{rng.randint(10**8, 10**9 - 1)}", "",
             "INVOICE", f"Invoice number: {num}", f"Invoice date: {_d(d0, fmt)}", f"Due date: {_d(due, fmt)}", "",
             "Bill to:", buyer, rng.choice(STREETS) + ", " + rng.choice(CITIES), "",
             "Description | Qty | Unit price | Amount"]
    lines += [f"{r['description']} | {r['quantity']} | {_money(r['unit_price'], cur)} | {_money(r['amount'], cur)}" for r in rows]
    lines += ["", f"Subtotal: {_money(sub, cur)}", f"VAT ({rate:.0%}): {_money(tax, cur)}", f"Total due: {_money(total, cur)}",
              "", f"Payment terms: {(due - d0).days} days. IBAN: EG{rng.randint(10**20, 10**21 - 1)}",
              f"Questions: billing@{seller.split()[0].lower()}.example"]
    truth = {"invoice_number": num, "invoice_date": d0.isoformat(), "due_date": due.isoformat(), "seller": seller,
             "buyer": buyer, "currency": cur[0], "subtotal": round(sub, 2), "tax": tax, "total": total, "line_items": rows}
    return Doc(f"invoice_{i:03d}", "invoice", lines, truth)


def receipt(rng: random.Random, i: int) -> Doc:
    shop = rng.choice(["Harbor Coffee Roasters", "Corner Market", "Green Basket Grocery", "City Pharmacy", "Nile Bakery"])
    cur = rng.choice(CURRENCIES)
    d0 = date(2025, 1, 1) + timedelta(days=rng.randint(0, 330))
    items = [(rng.choice(["Cappuccino", "Croissant", "Water 1.5L", "Bread", "Milk 1L", "Apples 1kg", "Painkillers", "Notebook"]),
              round(rng.uniform(1.5, 12), 2)) for _ in range(rng.randint(2, 6))]
    total = round(sum(p for _, p in items), 2)
    pay = rng.choice(["Card", "Cash", "Mobile wallet"])
    lines = [shop, rng.choice(STREETS), f"Tel {rng.randint(100, 999)} {rng.randint(1000, 9999)}", "",
             f"{_d(d0, '%d/%m/%Y')}  {rng.randint(8, 21):02d}:{rng.randint(0, 59):02d}", f"Receipt #{rng.randint(10000, 99999)}", ""]
    lines += [f"{n}  {_money(p, cur)}" for n, p in items]
    lines += ["", f"TOTAL  {_money(total, cur)}", f"Paid by: {pay}", "Thank you for your visit!"]
    truth = {"merchant": shop, "date": d0.isoformat(), "total": total, "currency": cur[0], "payment_method": pay}
    return Doc(f"receipt_{i:03d}", "receipt", lines, truth)


def purchase_order(rng: random.Random, i: int) -> Doc:
    buyer, supplier = rng.sample(COMPANIES, 2)
    cur = rng.choice(CURRENCIES)
    d0 = date(2025, 1, 1) + timedelta(days=rng.randint(0, 330))
    deliver = d0 + timedelta(days=rng.randint(7, 40))
    fmt = rng.choice(DATE_FORMATS)
    items = rng.sample(PRODUCTS, rng.randint(1, 4))
    rows = [(n, rng.randint(1, 20), p) for n, p in items]
    total = round(sum(q * p for _, q, p in rows), 2)
    num = f"PO-{rng.randint(10000, 99999)}"
    lines = [buyer, "PURCHASE ORDER", f"PO number: {num}", f"Order date: {_d(d0, fmt)}", f"Supplier: {supplier}",
             f"Requested delivery: {_d(deliver, fmt)}", "", "Item | Qty | Unit price"]
    lines += [f"{n} | {q} | {_money(p, cur)}" for n, q, p in rows]
    lines += ["", f"Order total: {_money(total, cur)}", f"Approved by: {rng.choice(PEOPLE)}",
              "Please quote the PO number on your invoice."]
    truth = {"po_number": num, "order_date": d0.isoformat(), "supplier": supplier, "buyer": buyer,
             "delivery_date": deliver.isoformat(), "total": total, "currency": cur[0]}
    return Doc(f"purchase_order_{i:03d}", "purchase_order", lines, truth)


def contract(rng: random.Random, i: int) -> Doc:
    a, b = rng.sample(COMPANIES, 2)
    kind = rng.choice(["Service Agreement", "Consulting Agreement", "Supply Agreement", "Software Licence Agreement"])
    d0 = date(2025, 1, 1) + timedelta(days=rng.randint(0, 330))
    months = rng.choice([6, 12, 24, 36])
    notice = rng.choice([30, 60, 90])
    fee = rng.choice([2500, 4800, 12000, 36000])
    cur = rng.choice(CURRENCIES)
    law = rng.choice(LAWS)
    signers = rng.sample(PEOPLE, 2)
    renew = rng.random() < 0.5
    lines = [kind.upper(), "", f"This {kind} (the \"Agreement\") is entered into on {_d(d0, '%d %B %Y')} (the \"Effective Date\")",
             f"between {a} (the \"Provider\") and {b} (the \"Client\").", "",
             "1. Services. The Provider shall deliver the services described in Schedule A.",
             f"2. Term. This Agreement starts on the Effective Date and continues for {months} months.",
             ("   It renews automatically for further 12-month periods unless either party gives notice." if renew else
              "   It ends at the end of the term unless the parties agree in writing to extend it."),
             f"3. Fees. The Client shall pay {_money(fee, cur)} per month, within 30 days of each invoice.",
             f"4. Termination. Either party may terminate this Agreement with {notice} days' written notice.",
             "5. Confidentiality. Each party shall keep the other party's confidential information secret.",
             "6. Limitation of liability. Neither party is liable for indirect or consequential loss.",
             f"7. Governing law. This Agreement is governed by {law}.", "",
             f"Signed for the Provider: {signers[0]}", f"Signed for the Client: {signers[1]}"]
    truth = {"title": kind, "party_a": a, "party_b": b, "effective_date": d0.isoformat(), "term_months": months,
             "notice_days": notice, "monthly_fee": float(fee), "currency": cur[0], "governing_law": law,
             "auto_renewal": renew, "signatories": signers}
    return Doc(f"contract_{i:03d}", "contract", lines, truth)


def letter(rng: random.Random, i: int) -> Doc:
    sender, rec = rng.sample(PEOPLE, 2)
    org = rng.choice(COMPANIES)
    d0 = date(2025, 1, 1) + timedelta(days=rng.randint(0, 330))
    topic = rng.choice(["the change to our opening hours", "your recent job application", "the community event next month",
                        "the delay in your order", "our new office address"])
    lines = [org, rng.choice(STREETS) + ", " + rng.choice(CITIES), "", _d(d0, "%d %B %Y"), "", f"Dear {rec},", "",
             f"I am writing to you about {topic}.",
             "We wanted to let you know in good time and thank you for your patience while we sort out the details.",
             "If you have any questions, please reply to this letter or call our office.", "", "Kind regards,", sender]
    truth = {"date": d0.isoformat(), "sender": sender, "recipient": rec}
    return Doc(f"letter_{i:03d}", "letter", lines, truth)


MAKERS = {"invoice": invoice, "receipt": receipt, "purchase_order": purchase_order, "contract": contract, "letter": letter}


def make_corpus(n_per_type: int = 12, seed: int = 7) -> list[Doc]:
    rng = random.Random(seed)
    return [MAKERS[t](rng, i) for t in MAKERS for i in range(n_per_type)]


def _font(size: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
              "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def to_pdf(doc: Doc) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setTitle(doc.doc_id)
    w, h = A4
    y = h - 60
    for line in doc.lines:
        size = 15 if line.isupper() and line else 10
        c.setFont("Helvetica-Bold" if size > 10 else "Helvetica", size)
        c.drawString(55, y, line.replace("€", "EUR ").replace("£", "GBP "))
        y -= 18 if size > 10 else 15
        if y < 60:
            c.showPage()
            y = h - 60
    c.save()
    return buf.getvalue()


def to_scan(doc: Doc, rng: random.Random) -> bytes:
    """A 'phone photo / scanner' look: grey paper, small rotation, blur, noise."""
    W, H = 1240, 1754  # A4 at 150 dpi
    img = Image.new("L", (W, H), 245)
    d = ImageDraw.Draw(img)
    y = 90
    for line in doc.lines:
        big = line.isupper() and bool(line)
        d.text((80, y), line.replace("€", "EUR ").replace("£", "GBP "), fill=20, font=_font(34 if big else 24))
        y += 50 if big else 38
    img = img.rotate(rng.uniform(-1.5, 1.5), expand=False, fillcolor=245, resample=Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    import numpy as np
    arr = np.asarray(img, dtype=float) + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 6, (H, W))
    img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def write_samples(out: Path, n_per_type: int = 12, scan_share: float = 0.34, seed: int = 7) -> int:
    """Write PDFs (and scans for about a third of documents) plus truth.json. Returns the number of files."""
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 1)
    truth = {}
    n = 0
    for doc in make_corpus(n_per_type, seed):
        if rng.random() < scan_share:
            name = f"{doc.doc_id}.jpg"
            (out / name).write_bytes(to_scan(doc, rng))
        else:
            name = f"{doc.doc_id}.pdf"
            (out / name).write_bytes(to_pdf(doc))
        truth[name] = {"doc_type": doc.doc_type, "fields": doc.truth, "text": "\n".join(doc.lines)}
        n += 1
    (out / "truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False))
    return n
