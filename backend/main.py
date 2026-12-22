import hashlib
import uuid
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import chunker, config as C, extract, images, models, rag, store

app = FastAPI(title="AI Tutor API")
app.mount("/static", StaticFiles(directory=C.ROOT / "frontend"), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(C.ROOT / "frontend" / "index.html")


@app.exception_handler(models.ModelUnavailable)
async def model_error(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are allowed.")
    limit = C.MAX_PDF_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"PDF exceeds {C.MAX_PDF_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF.")
    try:
        pages = extract.extract_pages(data)
        chunks = chunker.chunk_pages(pages)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not chunks:
        raise HTTPException(422, "No usable text found in PDF.")
    vectors = np.vstack([models.embed([c["text"] for c in chunks[i:i + 16]])
                         for i in range(0, len(chunks), 16)])
    items, image_vectors = images.build_index(hashlib.sha256(data).hexdigest())
    topic_id = uuid.uuid4().hex
    store.save(topic_id, {"filename": file.filename, "pages": len(pages), "chunks": chunks,
                          "images": items, "model_key": C.model_key()}, vectors, image_vectors)
    return {"topicId": topic_id, "filename": file.filename, "pages": len(pages), "chunks": len(chunks),
            "embedding_shape": list(vectors.shape)}


class ChatInput(BaseModel):
    topicId: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=500)


def load_topic(topic_id):
    try:
        result = store.load(topic_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid topicId.") from exc
    if result is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return result


@app.post("/chat")
def chat(body: ChatInput):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Question cannot be empty.")
    meta, vectors, image_vectors = load_topic(body.topicId)
    if meta["model_key"] != C.model_key():
        raise HTTPException(409, "This topic uses a different embedding model. Upload the PDF again.")
    result = rag.answer(question, meta["chunks"], vectors, meta["images"])
    image = images.pick_image(question, result["answer"], meta["images"], image_vectors, result["grounded"])
    return {"question": question, "answer": result["answer"], "image": image,
            "sources": result["sources"], "grounded": result["grounded"],
            "debug": {"top_score": round(result["top_score"], 3)}}


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    meta, _, _ = load_topic(topic_id)
    return [{**item, "url": "/static/images/" + item["filename"]} for item in meta["images"]]
