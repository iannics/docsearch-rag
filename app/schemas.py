from datetime import datetime
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    StringConstraints,
    field_validator,
)


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.lower()


class UserRead(BaseModel):
    """Public view of a user: never includes the password hash."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    email: EmailStr
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class DocumentRead(BaseModel):
    id: int
    filename: str
    size_bytes: int
    chunk_count: int
    created_at: datetime


class SearchRequest(BaseModel):
    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    top_k: int = Field(default=5, ge=1, le=50)


class SearchResult(BaseModel):
    document_id: int
    filename: str
    chunk_id: int
    position: int
    # Cosine similarity between query and passage: higher is closer.
    score: float
    text: str
    start_offset: int
    end_offset: int


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


class Source(SearchResult):
    # The number the answer uses to cite this passage, e.g. 2 for "[2]".
    citation: int


class AskResponse(BaseModel):
    answer: str
    # Only the passages the answer cites, in order of first citation.
    sources: list[Source]
