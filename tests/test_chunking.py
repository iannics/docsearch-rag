from itertools import pairwise

import pytest

from app.services.chunking import TextChunk, chunk_text


def assert_offsets_match(text: str, chunks: list[TextChunk]) -> None:
    for chunk in chunks:
        assert text[chunk.start : chunk.end] == chunk.text


def test_empty_text_has_no_chunks() -> None:
    assert chunk_text("") == []


def test_whitespace_only_text_has_no_chunks() -> None:
    assert chunk_text("  \n\n \t ") == []


def test_short_text_is_one_chunk_without_surrounding_whitespace() -> None:
    text = "\n  Hello world.  \n"

    chunks = chunk_text(text, size=100, overlap=10)

    assert chunks == [TextChunk(text="Hello world.", start=3, end=15)]


def test_chunks_respect_size_and_offsets() -> None:
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(20))

    chunks = chunk_text(text, size=300, overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 300 for chunk in chunks)
    assert_offsets_match(text, chunks)


def test_paragraphs_are_not_split_when_they_fit() -> None:
    paragraphs = ["a" * 80, "b" * 80, "c" * 80]
    text = "\n\n".join(paragraphs)

    chunks = chunk_text(text, size=100, overlap=0)

    assert [chunk.text for chunk in chunks] == paragraphs


def test_consecutive_chunks_overlap() -> None:
    text = " ".join(f"w{i:03d}" for i in range(200))  # 5-character words

    chunks = chunk_text(text, size=100, overlap=30)

    for previous, current in pairwise(chunks):
        assert current.start < previous.end  # they overlap...
        assert previous.end - current.start <= 30  # ...by at most `overlap`
        assert current.end > previous.end  # and every chunk adds new text
    assert_offsets_match(text, chunks)


def test_no_overlap_when_disabled() -> None:
    text = " ".join(f"w{i:03d}" for i in range(200))

    chunks = chunk_text(text, size=100, overlap=0)

    for previous, current in pairwise(chunks):
        assert current.start >= previous.end


def test_whole_text_is_covered() -> None:
    text = "One sentence. Another one here. " * 50

    chunks = chunk_text(text, size=120, overlap=20)

    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start, chunk.end))
    assert all(i in covered for i, char in enumerate(text) if not char.isspace())


def test_word_longer_than_size_is_cut() -> None:
    text = "x" * 250

    chunks = chunk_text(text, size=100, overlap=0)

    assert [len(chunk.text) for chunk in chunks] == [100, 100, 50]
    assert_offsets_match(text, chunks)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("text", size=size, overlap=overlap)
