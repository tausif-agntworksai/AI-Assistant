# -*- coding: utf-8 -*-
"""Reading streamed replies from each provider dialect.

Fixtures are shaped like what the providers send: SSE lines as raw bytes,
keep-alive comments, CRLF line ends, tool-call arguments split across chunks
and interleaved between two calls, and Hindi arriving as UTF-8 bytes — the
case `requests` would decode as Latin-1 if it were left to guess.
"""

import json
from types import SimpleNamespace

import pytest

from jarvis.cancel import Cancelled, CancelToken
from jarvis.llm.base import LlmError
from jarvis.llm.streaming import (StreamEvent, iter_sse, parse_chat_sse, parse_gemini_sse,
                                  post_sse)


def _sse(*payloads, done=True, crlf=False):
    """Raw byte lines of an event stream carrying these JSON payloads."""
    end = b"\r" if crlf else b""
    lines = [b": keep-alive" + end, b"" + end]
    for payload in payloads:
        lines += [b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + end,
                  b"" + end]
    if done:
        lines += [b"data: [DONE]" + end, b"" + end]
    return lines


def _collect():
    seen = []
    return seen, seen.append


def test_iter_sse_joins_multi_line_data_and_skips_comments():
    lines = [b": ping", b"", b"event: delta", b"data: one", b"data: two", b"", b"data: three"]
    assert list(iter_sse(lines)) == [("delta", "one\ntwo"), ("", "three")]


def test_hindi_survives_as_utf8_bytes():
    seen, sink = _collect()
    lines = _sse({"choices": [{"delta": {"content": "बैटरी पैंसठ प्रतिशत है।"}}]})
    completion = parse_chat_sse(iter_sse(lines), sink)
    assert completion.text == "बैटरी पैंसठ प्रतिशत है।"
    assert seen == [StreamEvent("text", "बैटरी पैंसठ प्रतिशत है।")]


def test_openai_text_arrives_piece_by_piece():
    seen, sink = _collect()
    lines = _sse({"choices": [{"delta": {"content": "Opening "}}]},
                 {"choices": [{"delta": {"content": "Chrome."}, "finish_reason": "stop"}]},
                 crlf=True)
    completion = parse_chat_sse(iter_sse(lines), sink)
    assert completion.text == "Opening Chrome." and not completion.tool_calls
    assert [e.text for e in seen] == ["Opening ", "Chrome."]


def test_interleaved_tool_call_fragments_are_joined_per_call():
    seen, sink = _collect()
    lines = _sse(
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "a", "function": {"name": "open_app", "arguments": "{\"ap"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 1, "id": "b", "function": {"name": "set_volume", "arguments": "{\"lev"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "p\": \"chrome\"}"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 1, "function": {"arguments": "el\": 40}"}}]},
            "finish_reason": "tool_calls"}]},
    )
    completion = parse_chat_sse(iter_sse(lines), sink)
    assert [(c.skill, c.args) for c in completion.tool_calls] == [
        ("open_app", {"app": "chrome"}), ("set_volume", {"level": 40})]
    assert [e.kind for e in seen] == ["tool", "tool"], "one signal per call, on its first fragment"


def test_a_content_filter_finish_is_a_refusal():
    _, sink = _collect()
    lines = _sse({"choices": [{"delta": {}, "finish_reason": "content_filter"}]})
    assert parse_chat_sse(iter_sse(lines), sink).refused


def test_an_error_object_mid_stream_raises():
    _, sink = _collect()
    lines = _sse({"choices": [{"delta": {"content": "Op"}}]},
                 {"error": {"message": "Rate limit reached", "code": 429}}, done=False)
    with pytest.raises(LlmError):
        parse_chat_sse(iter_sse(lines), sink)


def test_gemini_skips_thoughts_and_reports_a_function_call():
    seen, sink = _collect()
    lines = _sse(
        {"candidates": [{"content": {"parts": [{"text": "weighing it up", "thought": True}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "Turning it up."}]}}]},
        {"candidates": [{"content": {"parts": [
            {"functionCall": {"name": "set_volume", "args": {"level": 60}}}]},
            "finishReason": "STOP"}]},
        done=False,
    )
    completion = parse_gemini_sse(iter_sse(lines), sink)
    assert completion.text == "Turning it up."
    assert [(c.skill, c.args) for c in completion.tool_calls] == [("set_volume", {"level": 60})]
    assert [e.kind for e in seen] == ["text", "tool"]
    assert all("weighing" not in e.text for e in seen), "thinking is never spoken"


def test_gemini_safety_is_a_refusal():
    _, sink = _collect()
    lines = _sse({"candidates": [{"finishReason": "SAFETY"}]}, done=False)
    assert parse_gemini_sse(iter_sse(lines), sink).refused


def test_a_cancelled_turn_stops_reading():
    token = CancelToken()
    seen = []

    def sink(event):
        seen.append(event)
        token.cancel("user")

    lines = _sse({"choices": [{"delta": {"content": "One. "}}]},
                 {"choices": [{"delta": {"content": "Two."}}]})
    with pytest.raises(Cancelled):
        parse_chat_sse(iter_sse(lines), sink, cancel=token)
    assert [e.text for e in seen] == ["One. "]


def test_a_stream_that_just_stops_is_a_lost_connection_not_a_short_reply():
    """No [DONE] and no finish reason: the tail — maybe a tool call's
    arguments — never arrived, and running half a tool call is worse than none."""
    _, sink = _collect()
    lines = _sse({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"name": "send_message", "arguments": "{\"to\": \"Sa"}}]}}]},
        done=False)
    with pytest.raises(LlmError) as caught:
        parse_chat_sse(iter_sse(lines), sink)
    assert caught.value.kind == "network"


def test_a_gemini_stream_without_a_finish_reason_is_lost_too():
    _, sink = _collect()
    lines = _sse({"candidates": [{"content": {"parts": [{"text": "Half an"}]}}]}, done=False)
    with pytest.raises(LlmError):
        parse_gemini_sse(iter_sse(lines), sink)


# --- the HTTP side (OpenAI-compatible and Gemini) ----------------------------


class _FakeResponse:
    """A streamed `requests` response whose socket can be shut from outside."""

    def __init__(self, lines, status=200, text="", fail_at=None):
        self.status_code = status
        self.text = text
        self._lines = lines
        self._fail_at = fail_at
        self.closed = False
        self.shut = False
        self.raw = SimpleNamespace(shutdown=self._shutdown)

    def _shutdown(self):
        self.shut = True

    def iter_lines(self):
        for index, line in enumerate(self._lines):
            if self.shut or index == self._fail_at:
                raise ConnectionError("connection reset")  # what a dead socket raises
            yield line

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.fixture
def fake_post(monkeypatch):
    import requests

    sent = {}

    def install(response):
        def post(url, **kwargs):
            sent.update(url=url, **kwargs)
            return response
        monkeypatch.setattr(requests, "post", post)
        return sent

    return install


def _chat(on_event, cancel=None):
    return post_sse("https://example.test/chat/completions", {"Authorization": "Bearer k"},
                    {"stream": True}, label="Example", provider="example", cancel=cancel,
                    parse=lambda events: parse_chat_sse(events, on_event, cancel))


def test_a_whole_stream_is_read_and_the_connection_released(fake_post):
    response = _FakeResponse(_sse({"choices": [{"delta": {"content": "Hi."},
                                                "finish_reason": "stop"}]}))
    sent = fake_post(response)
    seen, sink = _collect()
    assert _chat(sink).text == "Hi."
    assert sent["stream"] is True
    # Compressed, the events would be held back until a block filled.
    assert sent["headers"]["Accept-Encoding"] == "identity"
    assert response.closed


def test_an_http_error_is_classified_as_complete_would_classify_it(fake_post):
    fake_post(_FakeResponse([], status=401, text='{"error": "invalid api key"}'))
    with pytest.raises(LlmError) as caught:
        _chat(lambda event: None)
    assert caught.value.kind == "key"


def test_a_connection_dropped_mid_reply_is_a_network_error(fake_post):
    fake_post(_FakeResponse(_sse({"choices": [{"delta": {"content": "One. "}}]},
                                 {"choices": [{"delta": {"content": "Two."}}]}), fail_at=3))
    with pytest.raises(LlmError) as caught:
        _chat(lambda event: None)
    assert caught.value.kind == "network"


def test_cancelling_shuts_the_socket_and_reads_as_cancelled(fake_post):
    """The read is blocked on the socket; shutting it is what unblocks it."""
    response = _FakeResponse(_sse({"choices": [{"delta": {"content": "One. "}}]},
                                  {"choices": [{"delta": {"content": "Two."}}]}))
    fake_post(response)
    token = CancelToken()
    with pytest.raises(Cancelled):
        _chat(lambda event: token.cancel("user"), cancel=token)
    assert response.shut and response.closed


def test_a_turn_already_cancelled_never_connects(fake_post):
    sent = fake_post(_FakeResponse([]))
    token = CancelToken()
    token.cancel("user")
    with pytest.raises(Cancelled):
        _chat(lambda event: None, cancel=token)
    assert "url" not in sent


# --- Anthropic, through its SDK ---------------------------------------------


class _FakeMessageStream:
    def __init__(self, events, final, fail=None):
        self._events = events
        self._final = final
        self._fail = fail
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def __iter__(self):
        for event in self._events:
            if self.closed:
                raise RuntimeError("stream closed")
            yield event
        if self._fail is not None:
            raise self._fail

    def close(self):
        self.closed = True

    def get_final_message(self):
        return self._final


def _anthropic(monkeypatch, events, final, fail=None):
    from jarvis.llm import anthropic_provider

    sent = {}
    live = _FakeMessageStream(events, final, fail)

    def stream(**kwargs):
        sent.update(kwargs)
        return live

    client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
    monkeypatch.setattr(anthropic_provider, "_client", lambda api_key: client)
    return anthropic_provider, sent, live


def _text(value):
    return SimpleNamespace(type="text", text=value)


_FINAL = SimpleNamespace(stop_reason="end_turn", content=[_text("Hello there.")])


def test_anthropic_streams_text_but_never_its_thinking(monkeypatch):
    provider, sent, _ = _anthropic(monkeypatch, [
        SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type="thinking")),
        SimpleNamespace(type="thinking", thinking="the user wants a greeting"),
        _text("Hello "), _text("there."),
    ], _FINAL)
    seen, sink = _collect()
    completion = provider.stream("sys", [], [], "sk-ant-x", "", on_event=sink)
    assert completion.text == "Hello there."
    assert [(e.kind, e.text) for e in seen] == [("text", "Hello "), ("text", "there.")]
    # The same request `complete` makes: thinking on, the system prompt cached.
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_signals_a_tool_call_as_its_block_begins(monkeypatch):
    final = SimpleNamespace(stop_reason="tool_use", content=[
        SimpleNamespace(type="tool_use", name="open_app", input={"app": "chrome"})])
    provider, _, _ = _anthropic(monkeypatch, [
        SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type="tool_use")),
    ], final)
    seen, sink = _collect()
    completion = provider.stream("sys", [], [], "sk-ant-x", "", on_event=sink)
    assert [e.kind for e in seen] == ["tool"]
    assert [(c.skill, c.args) for c in completion.tool_calls] == [("open_app", {"app": "chrome"})]


def test_anthropic_cancel_closes_the_stream(monkeypatch):
    provider, _, live = _anthropic(monkeypatch, [_text("One. "), _text("Two.")], _FINAL)
    token = CancelToken()
    with pytest.raises(Cancelled):
        provider.stream("sys", [], [], "sk-ant-x", "",
                        on_event=lambda event: token.cancel("user"), cancel=token)
    assert live.closed


def test_anthropic_stream_that_never_finished_is_a_lost_connection(monkeypatch):
    unfinished = SimpleNamespace(stop_reason=None, content=[_text("Half")])
    provider, _, _ = _anthropic(monkeypatch, [_text("Half")], unfinished)
    with pytest.raises(LlmError) as caught:
        provider.stream("sys", [], [], "sk-ant-x", "", on_event=lambda event: None)
    assert caught.value.kind == "network"


def test_anthropic_dropped_connection_is_a_network_error(monkeypatch):
    import httpx

    provider, _, _ = _anthropic(monkeypatch, [_text("One. ")], _FINAL,
                                fail=httpx.RemoteProtocolError("peer closed connection"))
    with pytest.raises(LlmError) as caught:
        provider.stream("sys", [], [], "sk-ant-x", "", on_event=lambda event: None)
    assert caught.value.kind == "network"
