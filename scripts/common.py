from pathlib import Path
import hashlib
from backend import extract, chunker, models, images
import numpy as np


def index_pdf(path, size=140, overlap=30):
    data = Path(path).read_bytes()
    chunks = chunker.chunk_pages(extract.extract_pages(data), size, overlap)
    vectors = np.vstack([models.embed([c["text"] for c in chunks[i:i + 16]])
                         for i in range(0, len(chunks), 16)])
    items, image_vectors = images.build_index(hashlib.sha256(data).hexdigest())
    return chunks, vectors, items, image_vectors
