from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import Settings, get_settings
from app.db import DbSession
from app.deps import CurrentUser
from app.llm import LLM, LLMError, get_llm
from app.schemas import AskRequest, AskResponse, Source
from app.services.embeddings import Embedder, EmbeddingError, get_embedder
from app.services.prompting import SYSTEM_PROMPT, build_prompt, cited_numbers
from app.services.retrieval import retrieve

router = APIRouter(prefix="/ask", tags=["ask"])

SettingsDep = Annotated[Settings, Depends(get_settings)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
LLMDep = Annotated[LLM, Depends(get_llm)]

NO_PASSAGES_ANSWER = "No passage in your documents is related to this question."


@router.post("")
def ask(
    request: AskRequest,
    user: CurrentUser,
    db: DbSession,
    embedder: EmbedderDep,
    llm: LLMDep,
    settings: SettingsDep,
) -> AskResponse:
    """Answer a question from the current user's documents, citing passages as [1], [2], ...

    When no passage reaches the minimum similarity the model is not called at all.
    """
    try:
        hits = retrieve(
            db,
            embedder,
            user.id,
            request.question,
            settings.ask_top_k,
            settings.min_similarity,
        )
    except EmbeddingError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if not hits:
        return AskResponse(answer=NO_PASSAGES_ANSWER, sources=[])

    try:
        answer = llm.generate(SYSTEM_PROMPT, build_prompt(request.question, hits))
    except LLMError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    sources: list[Source] = []
    for number in cited_numbers(answer, len(hits)):
        hit = hits[number - 1]  # passages are numbered from 1
        sources.append(
            Source(
                citation=number,
                document_id=hit.document_id,
                filename=hit.filename,
                chunk_id=hit.chunk_id,
                position=hit.position,
                score=round(hit.score, 4),
                text=hit.text,
                start_offset=hit.start_offset,
                end_offset=hit.end_offset,
            )
        )
    return AskResponse(answer=answer, sources=sources)
