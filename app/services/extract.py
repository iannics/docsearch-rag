"""Extract plain text from uploaded files."""

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

TEXT_SUFFIXES = {".txt", ".md"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}


class UnsupportedFileTypeError(ValueError):
    pass


class ExtractionError(ValueError):
    """The file has a supported type but its content cannot be read."""


def extract_text(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in TEXT_SUFFIXES:
        text = _decode_text(data)
    elif suffix == ".pdf":
        text = _read_pdf(data)
    else:
        raise UnsupportedFileTypeError(suffix or "(no extension)")
    # PostgreSQL text columns cannot store NUL characters; some PDFs produce them.
    return text.replace("\x00", "")


def _decode_text(data: bytes) -> str:
    try:
        # utf-8-sig also strips the byte order mark some Windows editors add.
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError("text files must be UTF-8 encoded") from exc


def _read_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise ExtractionError("invalid or encrypted PDF") from exc
    # Blank line between pages, so the chunker treats a page break like a paragraph break.
    return "\n\n".join(pages)
