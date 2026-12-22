import json
import re
import numpy as np
from . import config as C, models

# The diagrams are figures from this exact chapter, so other PDFs do not get unrelated pictures.
SOUND_SHA256 = "4e14874d33279668e047ca85f23a2faed321369327e65a7f2ec9d1f1d00e4ee2"
ITEMS = json.loads((C.ROOT / "backend" / "images.json").read_text(encoding="utf-8"))


def build_index(file_hash):
    items = ITEMS if file_hash == SOUND_SHA256 else []
    if not items:
        return [], np.empty((0, 0), dtype="float32")
    texts = [f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in items]
    return items, models.embed(texts)


def matching_indices(question, items):
    # Require the question to mention a feature actually shown in the figure.
    # The answer may mention related concepts that are absent from the question.
    normalized = " ".join(re.findall(r"[a-z0-9]+", question.lower()))
    def has_phrase(phrase):
        return f" {phrase} " in f" {normalized} "
    return [n for n, item in enumerate(items)
            if all(any(has_phrase(cue) for cue in group) for group in item["cues"])]


def pick_image(question, answer, items, vectors, grounded):
    if not grounded or not items:
        return None
    candidates = matching_indices(question, items)
    if not candidates:
        return None
    qv, av = models.embed([question, answer[:500]], query=True)
    scores = 0.6 * (vectors @ qv) + 0.4 * (vectors @ av)
    text = (question + " " + answer).lower()
    for n, item in enumerate(items):
        scores[n] += min(0.06, 0.02 * sum(k.lower() in text for k in item["keywords"]))
    best = max(candidates, key=lambda n: scores[n])
    if scores[best] < C.IMG_MIN_SIM:
        return None
    item = items[best]
    return {**item, "url": "/static/images/" + item["filename"], "score": round(float(scores[best]), 3)}
