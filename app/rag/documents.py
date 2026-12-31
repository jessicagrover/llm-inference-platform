from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


def extract_pages(filename: str, content: bytes):
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(BytesIO(content))

        return [
            (index + 1, page.extract_text() or "")
            for index, page in enumerate(reader.pages)
        ]

    if extension in (".txt", ".md"):
        return [(1, content.decode("utf-8"))]

    raise ValueError("Unsupported file format")


def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 40
):
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    return chunks