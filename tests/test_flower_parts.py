import pytest

from app import parse_flower_answer


def test_only_final_answer_is_parsed():
    parts = [
        {"thought": True, "text": "ignore"},
        {"text": '{"intent":"FLOWERS",'},
        {"text": '"message":"Hello","suggestions":[]}'},
    ]
    assert (
        parse_flower_answer(
            {"finishReason": "STOP", "content": {"parts": parts}}
        ).message
        == "Hello"
    )
    with pytest.raises(ValueError):
        parse_flower_answer({"finishReason": "MAX_TOKENS", "content": {"parts": parts}})
