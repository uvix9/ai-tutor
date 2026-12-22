"""Evaluate the golden set: python -m scripts.eval samples/Sound.pdf"""
import argparse
import json
from pathlib import Path
from backend import rag, images
from .common import index_pdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf")
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args()
    chunks, vectors, items, iv = index_pdf(args.pdf)
    golden = json.loads((Path(__file__).resolve().parents[1] / "tests/golden.json").read_text())
    rows = []
    for case in golden:
        result = rag.answer(case["q"], chunks, vectors)
        image = images.pick_image(case["q"], result["answer"], items, iv, result["grounded"])
        iid = image["id"] if image else None
        gate_ok = result["grounded"] == (not case.get("refuse", False))
        words_ok = all(w.lower() in result["answer"].lower() for w in case.get("words", []))
        image_ok = iid == case.get("image")
        row = {"q": case["q"], "answer": result["answer"], "score": round(result["top_score"], 3), "grounded": result["grounded"],
               "image": iid, "gate_ok": gate_ok, "words_ok": words_ok, "image_ok": image_ok}
        rows.append(row)
        print(f"{'OK' if gate_ok and words_ok and image_ok else 'CHECK'} {case['q']} | {iid}")
    print(f"Gate: {sum(r['gate_ok'] for r in rows)}/{len(rows)}")
    print(f"Expected words: {sum(r['words_ok'] for r in rows)}/{len(rows)}")
    print(f"Image: {sum(r['image_ok'] for r in rows)}/{len(rows)}")
    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
