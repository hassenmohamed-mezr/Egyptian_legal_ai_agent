import json

import httpx
import pytest
from pydantic import SecretStr

from app.answering.understand import MAX_ISSUES, SCHEMA, Issue, understand
from app.config import Settings
from app.llm.base import LLMError, RateLimited
from app.llm.groq import Groq
from app.llm.privacy import hide_personal_data

KEY = "gsk_secret"


def answer(content, **extra):
    return httpx.Response(
        200, json={"choices": [{"message": {"content": content}, **extra}], "usage": {"total_tokens": 7}}
    )


def groq(*responses, max_wait=10):
    """A client that gets these responses in turn, what it sent, and how long it waited."""
    sent, waits, left = [], [], list(responses)

    def handle(request):
        sent.append(request)
        response = left.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    llm = Groq(SecretStr(KEY), "openai/gpt-oss-20b", max_wait, httpx.MockTransport(handle), waits.append)
    return llm, sent, waits


def test_the_request_and_the_answer():
    llm, sent, _ = groq(answer('{"ok": true}'))
    assert llm.ask("التعليمات", "السؤال", SCHEMA) == {"ok": True}
    assert llm.tokens_used == 7
    body = json.loads(sent[0].content)
    assert sent[0].headers["authorization"] == f"Bearer {KEY}"
    assert [m["content"] for m in body["messages"]] == ["التعليمات", "السؤال"]
    assert body["response_format"]["json_schema"]["strict"] is True


def test_personal_data_does_not_leave():
    llm, sent, _ = groq(answer("{}"))
    llm.ask("", "رقمي 01012345678", SCHEMA)
    assert "01012345678" not in sent[0].content.decode()


def test_waits_when_the_limit_per_minute_is_reached():
    limited = httpx.Response(429, headers={"retry-after": "3"}, json={"error": {"message": "slow down"}})
    llm, sent, waits = groq(limited, answer("{}"))
    assert llm.ask("", "", SCHEMA) == {}
    assert (len(sent), waits) == (2, [3.0])


def test_does_not_wait_for_the_daily_limit():
    llm, sent, waits = groq(httpx.Response(429, headers={"retry-after": "7200"}))
    with pytest.raises(RateLimited) as error:
        llm.ask("", "", SCHEMA)
    assert (error.value.wait, len(sent), waits) == (7200, 1, [])


def test_tries_again_after_a_broken_connection():
    llm, sent, _ = groq(httpx.ConnectError("down"), httpx.Response(503), answer("{}"))
    assert llm.ask("", "", SCHEMA) == {}
    assert len(sent) == 3


def test_a_wrong_key_fails_at_once_and_is_not_printed():
    llm, sent, _ = groq(httpx.Response(401, json={"error": {"message": "Invalid API Key"}}))
    with pytest.raises(LLMError, match="401: Invalid API Key") as error:
        llm.ask("", "", SCHEMA)
    assert len(sent) == 1
    assert KEY not in str(error.value)
    assert KEY not in repr(Settings(_env_file=None, groq_api_key=KEY))


def test_a_cut_answer_is_an_error():
    llm, _, _ = groq(answer('{"issues": [', finish_reason="length"))
    with pytest.raises(LLMError, match="length"):
        llm.ask("", "", SCHEMA)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("بطاقتي ٢٩٩٠١٠١١٢٣٤٥٦٧", "بطاقتي [رقم قومي]"),
        ("كلمني 01012345678", "كلمني [رقم هاتف]"),
        ("كلمني +20 101 234 5678", "كلمني [رقم هاتف]"),
        ("ابعتلي على a.b@mail.com", "ابعتلي على [بريد إلكتروني]"),
        ("حسابي 1234-5678-9012-3456", "حسابي [رقم]"),
        ("مرتبي 12000 من 1/5/2019 والمادة 143", "مرتبي 12000 من 1/5/2019 والمادة 143"),
        ("من 2019-05-01 لحد 2024-05-01", "من 2019-05-01 لحد 2024-05-01"),
    ],
)
def test_hide_personal_data(text, expected):
    assert hide_personal_data(text) == expected


class FakeLLM:
    model = "fake"

    def __init__(self, *issues):
        self.issues = issues

    def ask(self, instructions, text, schema, max_tokens=1000):
        return {"issues": [{"question": q, "provision": p} for q, p in self.issues]}


def test_understand():
    assert understand(FakeLLM((" سؤال ", "قاعدة")), "") == [Issue("سؤال", "قاعدة")]
    assert understand(FakeLLM(("", "قاعدة")), "") == []
    assert len(understand(FakeLLM(*[("سؤال", "قاعدة")] * 9), "")) == MAX_ISSUES
