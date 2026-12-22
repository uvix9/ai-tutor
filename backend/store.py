import json
import re
import shutil
import tempfile
from pathlib import Path
import numpy as np
from . import config as C


def validate_id(topic_id):
    if not re.fullmatch(r"[a-f0-9]{32}", topic_id):
        raise ValueError("Invalid topicId")


def save(topic_id, metadata, vectors, image_vectors):
    validate_id(topic_id)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".upload-", dir=C.DATA_DIR))
    try:
        (temp / "index.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        np.save(temp / "vectors.npy", vectors)
        np.save(temp / "image_vectors.npy", image_vectors)
        temp.rename(C.DATA_DIR / topic_id)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def load(topic_id):
    validate_id(topic_id)
    folder = C.DATA_DIR / topic_id
    if not (folder / "index.json").exists():
        return None
    meta = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    return meta, np.load(folder / "vectors.npy", allow_pickle=False), np.load(folder / "image_vectors.npy", allow_pickle=False)
