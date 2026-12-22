"""Measure retrieval scores; run: python -m scripts.calibrate samples/Sound.pdf"""
import argparse
from backend import models
from .common import index_pdf

IN = ["How is sound produced?", "What is frequency?", "Why can't sound travel in vacuum?",
      "What is an echo?", "What are ultrasound uses?"]
OUT = ["Who won the cricket world cup?", "How do I bake a cake?", "What is the capital of France?",
       "Explain photosynthesis", "Write a python loop"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf")
    parser.add_argument("--size", type=int, default=140)
    parser.add_argument("--overlap", type=int, default=30)
    args = parser.parse_args()
    chunks, vectors, _, _ = index_pdf(args.pdf, args.size, args.overlap)
    def scores(questions):
        return [float((vectors @ models.embed([q], query=True)[0]).max()) for q in questions]
    inside, outside = scores(IN), scores(OUT)
    print("Chunks:", len(chunks), "size:", args.size, "overlap:", args.overlap)
    print("In scope:", [round(x, 3) for x in inside])
    print("Out of scope:", [round(x, 3) for x in outside])
    if min(inside) > max(outside):
        print("Candidate MIN_SIM:", round((min(inside) + max(outside)) / 2, 3))
    else:
        print("Scores overlap. Inspect retrieval before choosing a threshold.")


if __name__ == "__main__":
    main()
