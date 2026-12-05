"""Split text into overlapping chunks that try not to break paragraphs or sentences.

The text is first cut into small contiguous pieces, using the coarsest separator that makes
each piece fit (paragraph, then line, then sentence, then word, then raw characters).
Consecutive pieces are then packed into chunks of at most `size` characters; each new chunk
starts with the last pieces of the previous one, up to `overlap` characters.

Every chunk keeps its character offsets in the original text, so `text[start:end] == chunk.text`.
"""

from dataclasses import dataclass

# From coarsest to finest. "" means "cut anywhere": the last resort for very long words.
SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True)
class TextChunk:
    text: str
    start: int
    end: int


Span = tuple[int, int]


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[TextChunk]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size - 1")

    pieces = _split(text, 0, len(text), size, SEPARATORS)
    chunks: list[TextChunk] = []
    first = 0
    while first < len(pieces):
        # Greedily extend the chunk while it fits.
        last = first
        while last + 1 < len(pieces) and pieces[last + 1][1] - pieces[first][0] <= size:
            last += 1

        chunk = _trimmed(text, pieces[first][0], pieces[last][1])
        if chunk is not None:
            chunks.append(chunk)
        if last == len(pieces) - 1:
            break

        # Step back over the tail of this chunk to build the overlap. Two conditions:
        # the overlap stays within `overlap`, and the next chunk can still take the next
        # new piece (otherwise it would be a subset of this one).
        next_first = last + 1
        end, next_end = pieces[last][1], pieces[last + 1][1]
        while (
            next_first - 1 > first
            and end - pieces[next_first - 1][0] <= overlap
            and next_end - pieces[next_first - 1][0] <= size
        ):
            next_first -= 1
        first = next_first
    return chunks


def _split(text: str, start: int, end: int, size: int, separators: tuple[str, ...]) -> list[Span]:
    """Cut `text[start:end]` into contiguous spans of at most `size` characters.

    Separators stay attached to the span before them, so the spans cover the text exactly.
    """
    if end - start <= size:
        return [(start, end)]

    separator, finer = separators[0], separators[1:]
    if separator == "":
        return [(i, min(i + size, end)) for i in range(start, end, size)]

    spans: list[Span] = []
    position = start
    while position < end:
        index = text.find(separator, position, end)
        cut = end if index == -1 else index + len(separator)
        if cut - position <= size:
            spans.append((position, cut))
        else:
            spans.extend(_split(text, position, cut, size, finer))
        position = cut
    return spans


def _trimmed(text: str, start: int, end: int) -> TextChunk | None:
    """Drop surrounding whitespace, adjusting the offsets; None if nothing is left."""
    raw = text[start:end]
    stripped = raw.strip()
    if not stripped:
        return None
    start += len(raw) - len(raw.lstrip())
    return TextChunk(text=stripped, start=start, end=start + len(stripped))
