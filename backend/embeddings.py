"""Convenience wrapper for embedding one text."""
from .models import embed


def generate_embedding(text):
    return embed([text])[0].tolist()
