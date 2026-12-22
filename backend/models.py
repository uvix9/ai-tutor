"""Ollama adapters and a deterministic offline mode for plumbing checks."""
import hashlib
import json
import re
import numpy as np
import requests
from . import config as C


class ModelUnavailable(RuntimeError):
    pass


def _post(endpoint, payload, timeout):
    try:
        response = requests.post(C.OLLAMA_URL + endpoint, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise ModelUnavailable(
            "Ollama is unavailable or the model is missing. Start Ollama and pull the configured models."
        ) from exc


def _fake(text):
    v = np.zeros(256, dtype=np.float32)
    for word in re.findall(r"[a-z]+", text.lower()):
        if len(word) >= 3:
            i = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % len(v)
            v[i] += 1
    return v


def embed(texts, query=False):
    if not texts:
        raise ValueError("Cannot embed an empty list")
    if C.FAKE_MODELS:
        matrix = np.stack([_fake(t) for t in texts])
    else:
        # mxbai recommends an instruction on queries; nomic uses task prefixes.
        model = C.EMBED_MODEL.lower()
        if "nomic-embed-text" in model:
            prefix = "search_query: " if query else "search_document: "
        elif "mxbai-embed" in model and query:
            prefix = "Represent this sentence for searching relevant passages: "
        else:
            prefix = ""
        data = _post("/api/embed", {
            "model": C.EMBED_MODEL, "input": [prefix + t for t in texts]
        }, 120)
        matrix = np.asarray(data["embeddings"], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise ModelUnavailable("The embedding model returned an unexpected shape.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def chat(system, user, schema=None):
    if C.FAKE_MODELS:
        if schema is not None:
            data = json.loads(user)
            stop = {"what", "when", "does", "with", "from", "that", "this", "have", "will", "your", "how"}
            words = set(re.findall(r"[a-z]{4,}", data["question"].lower())) - stop
            scored = [(len(words & set(re.findall(r"[a-z]{4,}", item["text"].lower()))), item["id"])
                      for item in data["sentences"]]
            best = max(scored, default=(0, 0))
            return json.dumps({"ids": [best[1]] if best[0] else []})
        return "[Offline placeholder] " + user[-160:]
    payload = {
        "model": C.CHAT_MODEL, "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if schema is not None:
        payload["format"] = schema
    data = _post("/api/chat", payload, 180)
    return data["message"]["content"].strip()
