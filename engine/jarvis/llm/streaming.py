"""Reading a provider's reply as it is written.

Every provider streams in its own dialect; this module turns each into the
same two events — a piece of text, or "a tool call has begun" — and, at the
end, the same `Completion` the non-streaming path returns. The adapters
(`anthropic_provider`, `openai_compatible`, `gemini_provider`) only open the
connection and hand the lines over.

The one trap worth naming: `requests` decodes `text/event-stream` as
ISO-8859-1 when the server names no charset, which turns every Devanagari
character into mojibake. Lines are read as bytes and decoded as UTF-8 here.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Literal

from ..cancel import Cancelled, CancelToken
from .base import REQUEST_TIMEOUT, Completion, LlmError, ToolCall, classify

log = logging.getLogger(__name__)

#: Seconds to open the connection. The read timeout is the ordinary
#: REQUEST_TIMEOUT, which for a stream is the longest silence between events.
CONNECT_TIMEOUT = 10


def _ended_early(provider: str) -> LlmError:
    """A stream that stopped without saying it was finished.

    Worth catching rather than treating as a short reply: the last thing cut
    off may be a tool call's arguments, and running `send_message` with half
    its JSON is worse than running nothing.
    """
    return LlmError(f"{provider} stream ended early",
                    "I lost the connection to the model part-way through.", "network")


@dataclass(frozen=True)
class StreamEvent:
    """What the brain is told while the reply is arriving."""

    kind: Literal["text", "tool"]
    text: str = ""


EventSink = Callable[[StreamEvent], None]


def iter_sse(lines: Iterable[bytes | str]) -> Iterator[tuple[str, str]]:
    """(event name, data) pairs from the raw lines of a text/event-stream.

    Blank lines end an event; lines starting with ":" are keep-alive comments;
    several "data:" lines in one event are joined with newlines.
    """
    event, data = "", []
    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        line = line.rstrip("\r")
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = "", []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if name == "event":
            event = value
        elif name == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


def _check(cancel: CancelToken | None) -> None:
    if cancel is not None:
        cancel.check()


def _error_from(payload: dict[str, Any], provider: str) -> LlmError:
    error = payload.get("error") or {}
    message = error.get("message") if isinstance(error, dict) else str(error)
    status = error.get("code") if isinstance(error, dict) else None
    kind, friendly = classify(status if isinstance(status, int) else None, str(message or ""))
    return LlmError(f"{provider} stream error: {str(message)[:300]}", friendly, kind)


def parse_chat_sse(events: Iterable[tuple[str, str]], on_event: EventSink,
                   cancel: CancelToken | None = None,
                   provider: str = "openai") -> Completion:
    """An OpenAI-shaped `/chat/completions` stream (OpenAI, Groq, DeepSeek, Mistral).

    Tool calls arrive as fragments — a name in the first, the JSON arguments
    spread across the rest — keyed by `index`. They are joined per call and
    parsed only once the stream is over; `tool` fires on a call's first
    fragment, which is the moment the model's own words stop counting.
    """
    from .openai_compatible import _parse_arguments

    text: list[str] = []
    calls: dict[Any, dict[str, Any]] = {}
    finish = ""
    done = False
    for _event, data in events:
        _check(cancel)
        if data.strip() == "[DONE]":
            done = True
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        if chunk.get("error"):
            raise _error_from(chunk, provider)
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            if piece:
                text.append(piece)
                on_event(StreamEvent("text", piece))
            # Reasoning models stream their thinking separately; never spoken.
            for fragment in delta.get("tool_calls") or []:
                key = fragment.get("index", fragment.get("id"))
                if key not in calls:
                    calls[key] = {"name": "", "args": []}
                    on_event(StreamEvent("tool"))
                function = fragment.get("function") or {}
                if function.get("name"):
                    calls[key]["name"] += function["name"]
                if function.get("arguments"):
                    calls[key]["args"].append(function["arguments"])
            finish = choice.get("finish_reason") or finish

    if not (done or finish):
        raise _ended_early(provider)
    tool_calls = [
        ToolCall(skill=call["name"], args=_parse_arguments("".join(call["args"]), call["name"]))
        for call in calls.values() if call["name"]
    ]
    return Completion(tool_calls=tool_calls, text="".join(text).strip(),
                      refused=finish == "content_filter")


def parse_gemini_sse(events: Iterable[tuple[str, str]], on_event: EventSink,
                     cancel: CancelToken | None = None) -> Completion:
    """A Gemini `streamGenerateContent?alt=sse` stream.

    Each event is a whole partial response. Text parts are new text; parts
    marked `thought` are the model's reasoning and are skipped; a
    `functionCall` part arrives complete.
    """
    text: list[str] = []
    calls: list[ToolCall] = []
    refused = False
    finished = False
    for _event, data in events:
        _check(cancel)
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        if chunk.get("error"):
            raise _error_from(chunk, "gemini")
        if (chunk.get("promptFeedback") or {}).get("blockReason"):
            refused = finished = True
        for candidate in chunk.get("candidates") or []:
            if candidate.get("finishReason"):
                finished = True
            if candidate.get("finishReason") == "SAFETY":
                refused = True
            for part in (candidate.get("content") or {}).get("parts") or []:
                if part.get("thought"):
                    continue
                if "functionCall" in part:
                    call = part["functionCall"] or {}
                    name = str(call.get("name") or "")
                    if name:
                        on_event(StreamEvent("tool"))
                        calls.append(ToolCall(skill=name, args=dict(call.get("args") or {})))
                elif part.get("text"):
                    text.append(part["text"])
                    on_event(StreamEvent("text", part["text"]))
    if not finished:
        raise _ended_early("gemini")
    return Completion(tool_calls=calls, text="".join(text).strip(), refused=refused)


def post_sse(url: str, headers: dict[str, str], body: dict[str, Any], *,
             label: str, provider: str, cancel: CancelToken | None,
             parse: Callable[[Iterator[tuple[str, str]]], Completion]) -> Completion:
    """POST `body`, read the reply as server-sent events, and `parse` them.

    Shared by the plain-HTTP adapters, and the owner of the three ways a
    stream ends badly: the provider refusing up front (an ordinary HTTP error,
    classified as `complete` would), the connection dropping part-way (a
    network failure, reported as one), and the user calling the turn off. For
    that last one the socket is shut from the cancelling thread — a read
    blocked on it would otherwise only notice at the model's next word.
    """
    import requests

    _check(cancel)
    try:
        response = requests.post(
            url,
            # Identity, because a compressing proxy would hold the events back
            # until it had a block worth compressing.
            headers={**headers, "Accept": "text/event-stream", "Accept-Encoding": "identity"},
            json=body, stream=True, timeout=(CONNECT_TIMEOUT, REQUEST_TIMEOUT),
        )
    except requests.RequestException as exc:
        _check(cancel)
        raise LlmError(str(exc), f"Couldn't reach {label}.", "network") from exc

    with response:
        if response.status_code >= 400:
            kind, friendly = classify(response.status_code, response.text)
            raise LlmError(f"{provider} HTTP {response.status_code}: {response.text[:400]}",
                           friendly, kind)
        if cancel is not None:
            cancel.on_cancel(lambda: _shut(response))
        try:
            return parse(iter_sse(response.iter_lines()))
        except (Cancelled, LlmError):
            _check(cancel)
            raise
        except Exception as exc:  # noqa: BLE001 - whatever a dropped socket raises
            _check(cancel)
            raise LlmError(f"{provider} stream broke: {type(exc).__name__}: {exc}",
                           f"I lost the connection to {label} part-way through.",
                           "network") from exc


def _shut(response: Any) -> None:
    """Unblock a read in progress on another thread, then release the socket."""
    try:
        response.raw.shutdown()
    except Exception:  # noqa: BLE001 - already closed, or never connected
        pass
    response.close()
