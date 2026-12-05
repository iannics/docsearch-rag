"""Find the chunks of a user's documents that are closest in meaning to a query."""

from dataclasses import dataclass

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.models import Chunk, Document
from app.services.embeddings import Embedder


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    document_id: int
    filename: str
    position: int
    text: str
    start_offset: int
    end_offset: int
    # Cosine similarity in [-1, 1]; 1 means same direction (same meaning, for the model).
    score: float


def search_chunks(
    db: Session,
    owner_id: int,
    query_vector: list[float],
    top_k: int,
    min_score: float = -1.0,
) -> list[SearchHit]:
    """The `top_k` chunks owned by `owner_id` nearest to `query_vector`, best first.

    Hits with a score below `min_score` are dropped, so fewer than `top_k` may be returned.
    """
    # The HNSW index returns candidates in distance order *before* the owner filter is applied.
    # By default it stops after `hnsw.ef_search` (40) candidates, so if other users own the
    # nearest chunks this user would get fewer than top_k results. An iterative scan keeps
    # fetching candidates until the LIMIT is filled. SET LOCAL lasts until the end of the
    # current transaction only, so it never leaks to other requests sharing the connection.
    db.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))

    # `<=>` in SQL: cosine distance = 1 - cosine similarity, from 0 (identical) to 2 (opposite).
    distance = Chunk.embedding.cosine_distance(query_vector)
    stmt = (
        # Explicit columns: loading Chunk itself would also fetch 1024 floats per row.
        select(
            Chunk.id,
            Chunk.document_id,
            Document.filename,
            Chunk.position,
            Chunk.text,
            Chunk.start_offset,
            Chunk.end_offset,
            distance.label("distance"),
        )
        .join(Chunk.document)
        .where(Document.owner_id == owner_id)
        # ORDER BY distance + LIMIT is the shape the HNSW index can serve.
        .order_by(distance)
        .limit(top_k)
    )

    hits = [
        SearchHit(
            chunk_id=row.id,
            document_id=row.document_id,
            filename=row.filename,
            position=row.position,
            text=row.text,
            start_offset=row.start_offset,
            end_offset=row.end_offset,
            score=1.0 - row.distance,
        )
        for row in db.execute(stmt)
    ]
    # Rows arrive best first, so this only trims the tail. Done here rather than in WHERE
    # to keep the query in the plain ORDER BY + LIMIT form the index is built for.
    return [hit for hit in hits if hit.score >= min_score]


def retrieve(
    db: Session,
    embedder: Embedder,
    owner_id: int,
    query: str,
    top_k: int,
    min_score: float = -1.0,
) -> list[SearchHit]:
    """Embed `query` with the same model used for the chunks, then search."""
    [query_vector] = embedder.embed([query])
    return search_chunks(db, owner_id, query_vector, top_k, min_score)
