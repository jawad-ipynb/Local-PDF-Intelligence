
from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_pages(
    pages,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    """
    Split PDF pages into overlapping word chunks.

    Args:
        pages: List of page dictionaries.
        chunk_size: Maximum words per chunk.
        overlap: Number of overlapping words.

    Returns:
        List of chunk dictionaries.
    """

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be greater than zero."
        )

    if overlap < 0:
        raise ValueError(
            "Overlap cannot be negative."
        )

    if overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []
    chunk_id = 0

    step = chunk_size - overlap

    for page_data in pages:

        page_number = page_data["page"]
        text = page_data["text"]

        words = text.split()

        if not words:
            continue

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            if chunk_text.strip():

                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page_number,
                    "text": chunk_text
                })

                chunk_id += 1

            if end >= len(words):
                break

            start += step

    return chunks
