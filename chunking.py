
"""Split PDF pages into overlapping word-based chunks."""


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 250,
    overlap: int = 40
) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    step = chunk_size - overlap
    chunks = []
    chunk_id = 0

    for page_data in pages:
        page_number = page_data["page"]
        text = page_data.get("text", "")
        words = text.split()

        for start in range(0, len(words), step):
            piece = words[start:start + chunk_size]

            if not piece:
                continue

            chunks.append({
                "chunk_id": chunk_id,
                "page": page_number,
                "text": " ".join(piece)
            })

            chunk_id += 1

            if start + chunk_size >= len(words):
                break

    return chunks


def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 40
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    words = text.split()
    step = chunk_size - overlap
    chunks = []

    for start in range(0, len(words), step):
        piece = words[start:start + chunk_size]

        if piece:
            chunks.append(" ".join(piece))

        if start + chunk_size >= len(words):
            break

    return chunks
