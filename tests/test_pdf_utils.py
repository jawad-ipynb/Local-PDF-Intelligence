
from io import BytesIO

import pytest

from pypdf import PdfWriter

from pdf_utils import extract_pdf


def create_test_pdf():

    writer = PdfWriter()

    writer.add_blank_page(
        width=300,
        height=300
    )

    buffer = BytesIO()

    writer.write(buffer)

    return buffer.getvalue()


def test_empty_pdf_bytes():

    with pytest.raises(ValueError):

        extract_pdf(b"")


def test_invalid_pdf():

    with pytest.raises(ValueError):

        extract_pdf(
            b"this is not a PDF"
        )


def test_blank_pdf():

    pdf_bytes = create_test_pdf()

    with pytest.raises(ValueError):

        extract_pdf(pdf_bytes)
