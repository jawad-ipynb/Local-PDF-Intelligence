
from chunking import chunk_pages, chunk_text


def test_chunk_pages_preserves_page_numbers():

    pages = [
        {
            "page": 1,
            "text": "one two three four five"
        },
        {
            "page": 2,
            "text": "six seven eight"
        }
    ]

    chunks = chunk_pages(
        pages,
        chunk_size=3,
        overlap=1
    )

    assert chunks[0]["page"] == 1

    assert any(
        item["page"] == 2
        for item in chunks
    )


def test_chunk_text_backward_compatibility():

    result = chunk_text(
        "a b c d",
        chunk_size=2,
        overlap=0
    )

    assert result == [
        "a b",
        "c d"
    ]
