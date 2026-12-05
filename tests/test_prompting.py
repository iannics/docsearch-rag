import pytest

from app.services.prompting import build_prompt, cited_numbers
from app.services.retrieval import SearchHit


def hit(text: str, filename: str = "notes.txt") -> SearchHit:
    return SearchHit(
        chunk_id=1,
        document_id=1,
        filename=filename,
        position=0,
        text=text,
        start_offset=0,
        end_offset=len(text),
        score=0.9,
    )


def test_passages_are_numbered_from_one_in_order() -> None:
    prompt = build_prompt(
        "Who painted it?",
        [hit("First passage.", "a.pdf"), hit("Second passage.", "b.md")],
    )

    assert "[1] (from a.pdf)\nFirst passage." in prompt
    assert "[2] (from b.md)\nSecond passage." in prompt
    assert prompt.index("[1]") < prompt.index("[2]")


def test_question_comes_after_the_passages() -> None:
    prompt = build_prompt("Who painted it?", [hit("A passage.")])

    assert prompt.endswith("Question: Who painted it?")
    assert prompt.index("A passage.") < prompt.index("Question:")


def test_passage_text_is_stripped() -> None:
    prompt = build_prompt("Q?", [hit("\n\n  A passage.  \n")])

    assert "[1] (from notes.txt)\nA passage.\n" in prompt


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("It was Leonardo [2].", [2]),
        ("First [3], then [1].", [3, 1]),
        ("Repeated [1] and again [1].", [1]),
        ("Grouped [1, 3] and adjacent [2][3].", [1, 3, 2]),
        ("Out of range [0] and [6], valid [5].", [5]),
        ("I don't know.", []),
        ("Brackets without numbers [a] or [ ].", []),
    ],
)
def test_cited_numbers(answer: str, expected: list[int]) -> None:
    assert cited_numbers(answer, passage_count=5) == expected
