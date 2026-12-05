from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from sqlalchemy import func, select

from app.config import Settings, get_settings
from app.db import DbSession
from app.deps import CurrentUser
from app.models import Chunk, Document
from app.schemas import DocumentRead
from app.services.chunking import chunk_text
from app.services.embeddings import Embedder, EmbeddingError, get_embedder
from app.services.extract import (
    SUPPORTED_SUFFIXES,
    ExtractionError,
    UnsupportedFileTypeError,
    extract_text,
)

router = APIRouter(prefix="/documents", tags=["documents"])

SettingsDep = Annotated[Settings, Depends(get_settings)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]


@router.post("", status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile,
    user: CurrentUser,
    db: DbSession,
    embedder: EmbedderDep,
    settings: SettingsDep,
) -> DocumentRead:
    """Store a .txt, .md or .pdf file as chunks with their embeddings.

    Runs synchronously: the response arrives when the document is searchable.
    """
    # Read one byte past the limit: enough to know the file is too large without loading it all.
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File larger than {settings.max_upload_bytes} bytes",
        )

    filename = file.filename or ""
    try:
        text = extract_text(filename, data)
    except UnsupportedFileTypeError:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Supported file types: {', '.join(sorted(SUPPORTED_SUFFIXES))}",
        ) from None
    except ExtractionError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    pieces = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not pieces:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail="No text found in file")

    try:
        vectors = embedder.embed([piece.text for piece in pieces])
    except EmbeddingError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    document = Document(
        owner_id=user.id,
        filename=filename[:255],
        size_bytes=len(data),
        chunks=[
            Chunk(
                position=i,
                text=piece.text,
                start_offset=piece.start,
                end_offset=piece.end,
                embedding=vector,
            )
            for i, (piece, vector) in enumerate(zip(pieces, vectors, strict=True))
        ],
    )
    db.add(document)
    db.commit()
    return DocumentRead(
        id=document.id,
        filename=document.filename,
        size_bytes=document.size_bytes,
        chunk_count=len(pieces),
        created_at=document.created_at,
    )


@router.get("")
def list_documents(user: CurrentUser, db: DbSession) -> list[DocumentRead]:
    """The current user's documents, newest first."""
    stmt = (
        select(Document, func.count(Chunk.id))
        .outerjoin(Document.chunks)
        .where(Document.owner_id == user.id)
        .group_by(Document.id)
        .order_by(Document.created_at.desc(), Document.id.desc())
    )
    return [
        DocumentRead(
            id=document.id,
            filename=document.filename,
            size_bytes=document.size_bytes,
            chunk_count=chunk_count,
            created_at=document.created_at,
        )
        for document, chunk_count in db.execute(stmt)
    ]


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: int, user: CurrentUser, db: DbSession) -> None:
    document = db.get(Document, document_id)
    # Someone else's document gets the same 404 as a missing one: ids are not revealed.
    if document is None or document.owner_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Document not found")
    db.delete(document)  # chunks go with it (ON DELETE CASCADE)
    db.commit()
