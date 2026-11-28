
import pytest

from chunking import chunk_pages


def test_chunk_pages_basic():

    pages = [{
        "page": 1,
        "text": "one two three four five six"
    }]

    chunks = chunk_pages(
        pages,
        chunk_size=4,
        overlap=1
    )

    assert len(chunks) == 2

    assert chunks[0]["text"] == (
        "one two three four"
    )

    assert chunks[1]["text"] == (
        "four five six"
    )


def test_chunk_metadata():

    pages = [{
        "page": 3,
        "text": "hello world"
    }]

    chunks = chunk_pages(
        pages,
        chunk_size=10,
        overlap=2
    )

    assert chunks[0]["page"] == 3
    assert chunks[0]["chunk_id"] == 0


def test_empty_page():

    pages = [{
        "page": 1,
        "text": ""
    }]

    chunks = chunk_pages(pages)

    assert chunks == []


def test_invalid_chunk_size():

    with pytest.raises(ValueError):

        chunk_pages(
            [],
            chunk_size=0,
            overlap=0
        )


def test_invalid_overlap():

    with pytest.raises(ValueError):

        chunk_pages(
            [],
            chunk_size=10,
            overlap=10
        )
