import re
from . import config as C

SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEADING = re.compile(r"^\d{1,2}\.\d(?:\.\d)?\s+[A-Za-z].{2,80}$")


def chunk_pages(pages, target=None, overlap=None):
    target = C.CHUNK_WORDS if target is None else target
    overlap = C.OVERLAP_WORDS if overlap is None else overlap
    if target < 10 or not 0 <= overlap < target:
        raise ValueError("Chunk size must be at least 10 and overlap smaller than size.")
    chunks = []
    section = "Chapter"
    for page in pages:
        paragraphs, current = [], []
        for line in page["text"].splitlines():
            if HEADING.match(line):
                if current:
                    paragraphs.append((section, " ".join(current)))
                section, current = line, []
            else:
                current.append(line)
        if current:
            paragraphs.append((section, " ".join(current)))
        for section, text in paragraphs:
            sentences = []
            for sentence in SENTENCE.split(text):
                words = sentence.split()
                sentences.extend(words[i:i + target] for i in range(0, len(words), target))
            buf = []
            def emit():
                if buf:
                    chunks.append({"id": f"c{len(chunks):03d}", "text": " ".join(w for s in buf for w in s),
                                   "pages": [page["page"]], "section": section})
            for sentence in sentences:
                if buf and sum(map(len, buf)) + len(sentence) > target:
                    emit()
                    tail, count = [], 0
                    for previous in reversed(buf):
                        if count + len(previous) > overlap:
                            break
                        tail.insert(0, previous)
                        count += len(previous)
                    buf = tail if count + len(sentence) <= target else []
                buf.append(sentence)
            emit()
    return chunks
