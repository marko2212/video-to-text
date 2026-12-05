"""Answers to questions about a transcript, while the meeting is still running.

One chat request per question: the model is given the transcript as it stands
and the earlier questions of the same meeting, and answers from them. Used by
the Live tab; UI-agnostic — it never imports Streamlit.
"""

from typing import Any

from openai import OpenAIError

import openai_api
import usage
from config import (
    ANSWER_MAX_RETRIES,
    ANSWER_MAX_TOKENS,
    ANSWER_TIMEOUT_SECONDS,
    ANSWER_TRANSCRIPT_MAX_CHARS,
    LIVE_WHO_BOTH,
    LIVE_WHO_LABELS,
    LIVE_WHO_ME,
    LIVE_WHO_THEM,
)
from exceptions import AnswerError
from logger import get_logger

logger = get_logger(__name__)

_PROMPT = (
    "You help the user during a meeting that is still going on. The first user "
    "message is the meeting's live transcript so far: speech recognised by a "
    "machine, so names and terms may be misheard, and the times in brackets are "
    "from the start of the meeting. A paragraph may begin, after its time, with "
    f'"{LIVE_WHO_LABELS[LIVE_WHO_ME]}:" (said by the user, into this computer\'s '
    f'microphone), "{LIVE_WHO_LABELS[LIVE_WHO_THEM]}:" (said by the others in '
    f'the call, without telling them apart) or "{LIVE_WHO_LABELS[LIVE_WHO_BOTH]}:" '
    "(both at once); the labels come from which device was loud and can be wrong, "
    "and a paragraph without one has no known speaker. Answer the "
    "user's questions from the transcript, briefly and directly, in the language "
    "of the question: the user reads the answer while the meeting continues. "
    "When the transcript does not hold the answer, say so in one sentence, then "
    "answer from general knowledge if you can, and say that you did."
)
_CUT_NOTE = "[The beginning of the transcript was left out: it is too long.]\n\n"


def _transcript_message(transcript: str) -> str:
    """Return the message that carries the transcript, cut at the start if huge."""
    text = transcript.strip()
    if len(text) > ANSWER_TRANSCRIPT_MAX_CHARS:
        text = text[-ANSWER_TRANSCRIPT_MAX_CHARS:]
        # From the first whole paragraph on: not from the middle of a sentence
        # whose time and first words were cut away.
        start = text.find("\n\n")
        text = _CUT_NOTE + (text[start + 2 :] if start != -1 else text)
    return f"The transcript so far:\n\n{text or '(nothing has been said yet)'}"


def answer(
    transcript: str,
    question: str,
    api_key: str,
    model: str,
    earlier: list[dict[str, str]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Answer one question about a transcript.

    Args:
        transcript: The transcript as it stands (it may still be growing).
        question: What the user asks.
        api_key: OpenAI API key.
        model: Chat model name (see ``ANSWER_MODELS``).
        earlier: The questions and answers before this one, oldest first, as
            ``{"role": "user" | "assistant", "content": ...}``.

    Returns:
        The answer, and the usage record of the request.

    Raises:
        OpenAIAccountError: If the key or the account is refused.
        AnswerError: If the request fails for any other reason, or the answer
            is empty (its ``usage_record`` then holds what was paid for).
    """
    messages = [
        {"role": "developer", "content": _PROMPT},
        {"role": "user", "content": _transcript_message(transcript)},
        *(earlier or []),
        {"role": "user", "content": question},
    ]
    client = openai_api.make_client(api_key)
    # The page waits for this answer with its live text standing still: one
    # retry, not the client's usual number (ANSWER_TIMEOUT_SECONDS each).
    client.max_retries = ANSWER_MAX_RETRIES
    try:
        response = client.chat.completions.create(
            model=model,
            max_completion_tokens=ANSWER_MAX_TOKENS,
            messages=messages,
            timeout=ANSWER_TIMEOUT_SECONDS,
        )
    except OpenAIError as exc:
        raise openai_api.translate_error(exc, AnswerError) from exc
    finally:
        client.close()
    record = usage.answer_record(response, model)
    choices = getattr(response, "choices", None) or []
    text = (choices[0].message.content or "").strip() if choices else ""
    logger.info(
        "Answer about a transcript: model=%s tokens in/out=%s/%s",
        model,
        record.get("input_tokens"),
        record.get("output_tokens"),
    )
    if not text:
        error = AnswerError("The model gave no answer; ask again.")
        error.usage_record = record
        raise error
    return text, record
