import random

import pytest

from docintel import classify, extract, generate, summarize
from docintel.evaluate import cer, same


def test_numbers_dates_and_names():
    assert extract.to_number("1,234.50") == 1234.5
    assert extract.to_number("1.234,50") == 1234.5
    assert extract.to_number("12") == 12
    assert extract.find_amount("Total due: EUR 1,276.05") == ("EUR", 1276.05)
    assert extract.find_amount("€99.00") == ("EUR", 99.0)
    assert extract.find_amount("1.050,00 EGP") == ("EGP", 1050.0)
    assert [d.isoformat() for d in extract.find_dates("14/03/2025, 2025-04-01, 25 May 2025, March 3, 2025, 25May2025")] == [
        "2025-03-14", "2025-04-01", "2025-05-25", "2025-03-03", "2025-05-25"]
    assert extract.fix_spacing("PeterNovak") == "Peter Novak"
    assert extract.fix_spacing("Bluefield Analytics GmbH") == "Bluefield Analytics GmbH"


def test_line_items_survive_ocr_separators_and_skip_totals():
    rows = extract.line_items([
        "Safety helmets / 1 / GBP 14.75 / GBP 14.75",
        "Printer paper A4, 5 reams | 2 | EUR 18.50 | EUR 37.00",
        "Data analysis consulting (hour) /7 / GBP 95.00 /GBP 665.00",
        "Total due: EUR 11,291.26",
        "Broken row | 2 | EUR 10.00 | EUR 25.00",
    ])
    assert [r["description"] for r in rows] == ["Safety helmets", "Printer paper A4, 5 reams", "Data analysis consulting (hour)", "Broken row"]
    assert [r["check_ok"] for r in rows] == [True, True, True, False]


def test_invoice_checks_catch_inconsistent_numbers():
    text = """ACME LTD
INVOICE
Invoice number: INV-2025-0001
Invoice date: 2025-03-01
Due date: 2025-02-01
Bill to:
Buyer Co
Widget | 2 | EUR 10.00 | EUR 20.00
Subtotal: EUR 25.00
VAT (20%): EUR 5.00
Total due: EUR 31.00"""
    fields, issues = extract.invoice(text, {})
    f = {x.name: x for x in fields}
    assert f["invoice_number"].value == "INV-2025-0001" and f["buyer"].value == "Buyer Co"
    assert any("add up" in i for i in issues)
    assert any("does not equal the total" in i for i in issues)
    assert any("due date is before" in i for i in issues)
    assert f["total"].confidence < 0.75  # inconsistent numbers go to review
    assert f["seller"].confidence < 0.75  # a layout guess always goes to review


def test_ocr_tolerant_labels():
    v, _ = extract.labeled("Pald by. Card", ["Paid by"], r"([A-Za-z ]{3,20})")
    assert v == "Card"
    v, _ = extract.labeled("Invoicenumber:INV-2025-0042", ["Invoice number"], r"([A-Z0-9\-]+)")
    assert v == "INV-2025-0042"


@pytest.mark.parametrize("kind", list(generate.MAKERS))
def test_every_template_extracts_its_truth_from_clean_text(kind):
    rng = random.Random(123)
    for i in range(5):
        doc = generate.MAKERS[kind](rng, i)
        fields, _ = extract.extract(kind, "\n".join(doc.lines))
        got = {f.name: f.value for f in fields}
        for k, tv in doc.truth.items():
            if k == "line_items":
                assert [r["amount"] for r in got[k]] == [r["amount"] for r in tv]
            else:
                assert same(got[k], tv), (kind, k, got[k], tv)


def test_classifier_handles_ocr_damage_and_unknowns():
    rng = random.Random(5)
    docs = generate.make_corpus(4, seed=2024)
    ok = sum(classify.classify(classify.ocr_noise("\n".join(d.lines), rng, p=0.1))[0] == d.doc_type for d in docs)
    assert ok / len(docs) >= 0.9
    assert classify.classify("")[0] == "other"


def test_summaries_and_cer():
    s = summarize.structured("invoice", {"invoice_number": "INV-1", "seller": "A", "buyer": "B", "total": 10.0, "tax": 2.0,
                                         "currency": "EUR", "invoice_date": "2025-01-01", "due_date": "2025-02-01", "line_items": [1, 2]})
    assert "INV-1" in s and "EUR 10.00" in s and "2 line items" in s
    text = "This agreement starts today. The client shall pay the provider monthly. Either party may terminate with notice. The weather is nice today."
    assert all(sent in text for sent in summarize.extractive(text, 2))  # extractive: copied, never invented
    assert cer("kitten", "sitting") == pytest.approx(3 / 7)
