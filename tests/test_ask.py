"""Questions about a transcript: one chat request, an answer, and its cost."""

import httpx
import openai
import pytest

import ask
import config
import openai_api
from exceptions import AnswerError, OpenAIAccountError

_MINI = config.DEFAULT_ANSWER_MODEL


class FakeChatClient:
    """Answers with ``answer`` (or raises it) and keeps the requests it got."""

    def __init__(self, answer):
        self.requests = []
        self.closed = False
        self._answer = answer
        completions = type("Completions", (), {"create": self.create})()
        self.chat = type("Chat", (), {"completions": completions})()

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if isinstance(self._answer, Exception):
            raise self._answer
        tokens = {"prompt_tokens": 10_000, "completion_tokens": 200}
        if self._answer is None:
            return type("Response", (), {"choices": [], "usage": tokens})()
        message = type("Message", (), {"content": self._answer})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice], "usage": tokens})()

    def close(self):
        self.closed = True


def _use(monkeypatch, client):
    keys = []
    monkeypatch.setattr(
        openai_api, "make_client", lambda key: keys.append(key) or client
    )
    client.keys = keys
    return client


def test_the_model_gets_the_transcript_the_earlier_questions_and_the_new_one(
    monkeypatch,
):
    client = _use(monkeypatch, FakeChatClient(" They asked for a discount. "))
    earlier = [
        {"role": "user", "content": "Who is on the call?"},
        {"role": "assistant", "content": "Two people from the client."},
    ]

    reply, record = ask.answer(
        "(0:05) Can you do ten percent off?", "What did they ask?", "k", _MINI, earlier
    )

    (sent,) = client.requests
    assert reply == "They asked for a discount."
    assert client.keys == ["k"] and client.closed
    assert sent["model"] == _MINI
    assert sent["max_completion_tokens"] == config.ANSWER_MAX_TOKENS
    assert sent["timeout"] == config.ANSWER_TIMEOUT_SECONDS
    roles = [message["role"] for message in sent["messages"]]
    assert roles == ["developer", "user", "user", "assistant", "user"]
    assert "(0:05) Can you do ten percent off?" in sent["messages"][1]["content"]
    assert sent["messages"][-1]["content"] == "What did they ask?"
    # 10,000 tokens in and 200 out at the mini model's prices.
    into, out = config.CHAT_PRICE_PER_MTOK[_MINI]
    assert record["kind"] == "answer"
    assert record["cost_usd"] == pytest.approx((10_000 * into + 200 * out) / 1e6)


def test_the_model_is_told_what_the_labels_before_a_paragraph_mean():
    """Without it "Me:" is one more speaker to the model, not whoever asks."""
    labels = config.LIVE_WHO_LABELS

    assert f'"{labels[config.LIVE_WHO_ME]}:" (said by the user' in ask._PROMPT
    assert f'"{labels[config.LIVE_WHO_THEM]}:" (said by the others' in ask._PROMPT
    assert f'"{labels[config.LIVE_WHO_BOTH]}:" (both at once)' in ask._PROMPT


def test_a_question_before_anything_was_said_is_still_answered(monkeypatch):
    client = _use(monkeypatch, FakeChatClient("Nothing has been said yet."))

    ask.answer("  ", "What was agreed?", "k", _MINI)

    assert "(nothing has been said yet)" in client.requests[0]["messages"][1]["content"]


def test_a_transcript_too_long_is_sent_without_its_beginning(monkeypatch):
    monkeypatch.setattr(ask, "ANSWER_TRANSCRIPT_MAX_CHARS", 20)
    client = _use(monkeypatch, FakeChatClient("ok"))

    ask.answer("the very first words " + "x" * 30 + " the last words", "?", "k", _MINI)

    carried = client.requests[0]["messages"][1]["content"]
    assert "beginning of the transcript was left out" in carried
    assert carried.endswith("the last words")
    assert "the very first words" not in carried


def test_a_cut_transcript_starts_at_a_whole_paragraph(monkeypatch):
    """It started in the middle of a sentence whose time and first words were gone."""
    monkeypatch.setattr(ask, "ANSWER_TRANSCRIPT_MAX_CHARS", 45)
    client = _use(monkeypatch, FakeChatClient("ok"))
    said = "(0:01) The first paragraph is long.\n\n(0:09) Second.\n\n(0:12) Third."

    ask.answer(said, "?", "k", _MINI)

    carried = client.requests[0]["messages"][1]["content"]
    assert carried.endswith(
        "left out: it is too long.]\n\n(0:09) Second.\n\n(0:12) Third."
    )


def test_one_question_does_not_wait_through_the_clients_usual_retries(monkeypatch):
    """Three retries of a minute each held the page, and the live text, for minutes."""
    client = _use(monkeypatch, FakeChatClient("ok"))

    ask.answer("(0:01) Hello.", "?", "k", _MINI)

    assert client.max_retries == config.ANSWER_MAX_RETRIES == 1
    assert config.ANSWER_TIMEOUT_SECONDS < 60


def test_an_empty_answer_is_an_error_that_still_says_what_it_cost(monkeypatch):
    client = _use(monkeypatch, FakeChatClient(None))

    with pytest.raises(AnswerError, match="no answer") as caught:
        ask.answer("(0:01) Hello.", "?", "k", _MINI)

    assert caught.value.usage_record["input_tokens"] == 10_000
    assert client.closed


def test_a_refused_key_is_an_account_error(monkeypatch):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    refusal = openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=request), body=None
    )
    client = _use(monkeypatch, FakeChatClient(refusal))

    with pytest.raises(OpenAIAccountError, match="API key"):
        ask.answer("(0:01) Hello.", "?", "k", _MINI)

    assert client.closed


def test_any_other_failure_is_an_answer_error(monkeypatch):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    _use(monkeypatch, FakeChatClient(openai.APIConnectionError(request=request)))

    with pytest.raises(AnswerError, match="Cannot reach OpenAI"):
        ask.answer("(0:01) Hello.", "?", "k", _MINI)
