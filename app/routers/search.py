from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import Settings, get_settings
from app.db import DbSession
from app.deps import CurrentUser
from app.schemas import SearchRequest, SearchResult
from app.services.embeddings import Embedder, EmbeddingError, get_embedder
from app.services.retrieval import retrieve

router = APIRouter(prefix="/search", tags=["search"])

SettingsDep = Annotated[Settings, Depends(get_settings)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]


@router.post("")
def search(
    request: SearchRequest,
    user: CurrentUser,
    db: DbSession,
    embedder: EmbedderDep,
    settings: SettingsDep,
) -> list[SearchResult]:
    """The passages of the current user's documents closest in meaning to the query, best first.

    Passages below the configured minimum similarity are left out, so the list can be empty.
    """
    try:
        hits = retrieve(
            db, embedder, user.id, request.query, request.top_k, settings.min_similarity
        )
    except EmbeddingError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return [
        SearchResult(
            document_id=hit.document_id,
            filename=hit.filename,
            chunk_id=hit.chunk_id,
            position=hit.position,
            score=round(hit.score, 4),
            text=hit.text,
            start_offset=hit.start_offset,
            end_offset=hit.end_offset,
        )
        for hit in hits
    ]
