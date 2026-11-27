
"""PDF extraction with page number preservation."""

from io import BytesIO
from pypdf import PdfReader


def extract_pdf(file_bytes) -> list[dict]:

    reader = PdfReader(BytesIO(file_bytes))

    pages = []

    for number, page in enumerate(reader.pages, start=1):

        try:
            text = page.extract_text(
                extraction_mode="layout"
            ) or ""

        except TypeError:
            text = page.extract_text() or ""

        pages.append({
            "page": number,
            "text": text.strip()
        })

    return pages
