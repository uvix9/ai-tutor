"""Read text blocks in column order and remove repeated print artifacts."""
import re
import pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)


def extract_pages(data):
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError("Not a valid PDF.") from exc
    pages = []
    with doc:
        if doc.needs_pass:
            raise ValueError("Password protected PDFs are not supported.")
        for number, page in enumerate(doc, 1):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            blocks.sort(key=lambda b: (0 if b[0] < mid - 15 else 1, round(b[1] / 3), b[0]))
            lines = []
            for block in blocks:
                for line in block[4].splitlines():
                    line = line.strip()
                    if not line or NOISE.fullmatch(line) or (lines and line == lines[-1]):
                        continue
                    lines.append(line)
            if lines:
                pages.append({"page": number, "text": "\n".join(lines)})
    if sum(len(p["text"]) for p in pages) < 30:
        raise ValueError("No extractable text found. Scanned PDFs require OCR, which is not supported.")
    return pages
