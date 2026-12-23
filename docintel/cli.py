"""Command line: python -m docintel <command>"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd


def main(argv: list[str] | None = None) -> None:
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(prog="docintel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("process", help="Process one or more files and store them")
    pr.add_argument("files", nargs="+", type=Path)
    pr.add_argument("--json", action="store_true", help="Print the full result as JSON")
    s = sub.add_parser("search", help="Full-text search over stored documents")
    s.add_argument("query")
    sub.add_parser("list", help="List stored documents")
    ex = sub.add_parser("export", help="Export fields to CSV and Excel")
    ex.add_argument("--out", type=Path, default=Path("exports"))
    sub.add_parser("evaluate", help="Accuracy against the sample documents' ground truth")
    g = sub.add_parser("make-samples", help="Regenerate the synthetic sample documents")
    g.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)

    from docintel import store
    from docintel.config import DB_URL, SAMPLES_DIR

    if args.cmd == "process":
        from docintel import pipeline
        from docintel.ingest import DocumentError
        eng = store.make_engine(DB_URL)
        for f in args.files:
            try:
                p = pipeline.process(f.read_bytes(), f.name)
            except DocumentError as e:
                print(f"{f.name}: REJECTED - {e}")
                continue
            doc_id, new = store.save(eng, p)
            if args.json:
                print(json.dumps({"id": doc_id, "doc_type": p.doc_type, "fields": [x.as_dict() for x in p.fields],
                                  "issues": p.issues, "summary": p.summary}, default=str, indent=1))
            else:
                print(f"{f.name}: #{doc_id} {p.doc_type} ({p.type_confidence:.0%}), OCR {'yes' if p.read.ocr_used else 'no'}, "
                      f"{p.seconds:.1f}s{'' if new else ' (already stored)'}\n  {p.summary}")
                for x in p.issues:
                    print(f"  ! {x}")
                if p.needs_review:
                    print(f"  review: {', '.join(p.needs_review)}")
    elif args.cmd == "search":
        print(store.search(store.make_engine(DB_URL), args.query).to_string(index=False))
    elif args.cmd == "list":
        print(store.documents(store.make_engine(DB_URL)).drop(columns=["summary"]).to_string(index=False))
    elif args.cmd == "export":
        eng = store.make_engine(DB_URL)
        args.out.mkdir(parents=True, exist_ok=True)
        t = store.export_tables(eng)
        t["documents"].to_csv(args.out / "documents.csv", index=False)
        t["line_items"].to_csv(args.out / "line_items.csv", index=False)
        (args.out / "documents.xlsx").write_bytes(store.excel(eng))
        print(f"Wrote documents.csv, line_items.csv and documents.xlsx to {args.out}")
    elif args.cmd == "evaluate":
        from docintel import evaluate
        r = evaluate.run()
        for k, v in r["summary"].items():
            print(f"{k:36} {v:.3f}" if isinstance(v, float) else f"{k:36} {v}")
        bf = r["by_field"]
        print("\nFields below 100%:")
        print(bf[bf["accuracy"] < 1].round(3).to_string(index=False))
    elif args.cmd == "make-samples":
        from docintel import generate
        out = args.out or SAMPLES_DIR
        print(f"Wrote {generate.write_samples(out)} synthetic documents to {out}")
