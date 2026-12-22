"""Programmatic chat helper. The topic ID comes from POST /upload."""
from . import rag, store


def generate_answer(question, topic_id):
    topic = store.load(topic_id)
    if topic is None:
        raise ValueError("Unknown topic ID")
    metadata, vectors, _ = topic
    return rag.answer(question, metadata["chunks"], vectors, metadata["images"])["answer"]
