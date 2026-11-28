
from io import BytesIO

from pypdf import PdfReader


def extract_pdf(file_bytes):
    """
    Extract text from a PDF.

    Args:
        file_bytes: PDF file content as bytes.

    Returns:
        List of dictionaries containing page number and text.
    """

    if not file_bytes:
        raise ValueError("The uploaded PDF is empty.")

    try:
        reader = PdfReader(BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(
            "Could not read the PDF. "
            "Please upload a valid PDF file."
        ) from exc

    if len(reader.pages) == 0:
        raise ValueError("The PDF contains no pages.")

    extracted_pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        text = text.strip()

        if text:
            extracted_pages.append({
                "page": page_number,
                "text": text
            })

    if not extracted_pages:
        raise ValueError(
            "No readable text was found in this PDF. "
            "It may be a scanned document requiring OCR."
        )

    return extracted_pages


def get_pdf_info(file_bytes):
    """
    Return basic PDF information.
    """

    reader = PdfReader(BytesIO(file_bytes))

    return {
        "page_count": len(reader.pages),
        "title": reader.metadata.title
        if reader.metadata else None,
        "author": reader.metadata.author
        if reader.metadata else None
    }
