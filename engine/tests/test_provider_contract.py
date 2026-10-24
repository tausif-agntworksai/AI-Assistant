# -*- coding: utf-8 -*-
"""Every provider must accept the call the Brain actually makes.

This exists because of a bug that took four of the six providers offline
without anyone noticing. `Brain.interpret` passes `effort=` to whichever
provider is selected; `openai_compatible.complete` did not declare it, so
OpenAI, Groq, DeepSeek and Mistral raised

    TypeError: complete() got an unexpected keyword argument 'effort'

on every single request. `Brain` catches broad exceptions so the assistant
stays up, so the user heard "I couldn't reach my brain just now" — which reads
as a network problem and sent anyone debugging it to the wrong place entirely.

Key validation never caught it because the probe in `llm/__init__.py` calls
`complete` with a different, shorter argument list than the Brain does.
"""

import inspect

import pytest

from jarvis import llm

#: Exactly what `Brain.interpret` passes. Keep this in step with `nlu/llm.py`;
#: that is the whole point of the file.
BRAIN_CALL = dict(
    system="you are a test",
    messages=[{"role": "user", "content": "hello"}],
    tools=[],
    api_key="test-key",
    model="test-model",
    max_tokens=2048,
    effort="low",
)


def _every_provider():
    from jarvis.llm import anthropic_provider, gemini_provider
    from jarvis.llm.openai_compatible import FLAVOURS, make_provider

    flavours = list(FLAVOURS) if not isinstance(FLAVOURS, dict) else list(FLAVOURS.values())
    providers = [(make_provider(f).id, make_provider(f).complete) for f in flavours]
    providers.append(("anthropic", anthropic_provider.complete))
    providers.append(("gemini", gemini_provider.complete))
    return providers


@pytest.mark.parametrize("name, complete", _every_provider(),
                         ids=lambda v: v if isinstance(v, str) else "")
def test_complete_accepts_the_brains_arguments(name, complete):
    """A signature mismatch here is invisible until someone switches provider."""
    try:
        inspect.signature(complete).bind(**BRAIN_CALL)
    except TypeError as exc:
        pytest.fail(f"{name}.complete cannot accept the Brain's call: {exc}")


def test_the_registry_lists_every_provider_we_checked():
    """A new provider must not slip past this file by not being enumerated."""
    listed = {p["id"] for p in llm.provider_list()}
    checked = {name for name, _ in _every_provider()}
    assert listed == checked, f"unchecked providers: {listed - checked}"


def _brain_calls() -> dict[str, list[set[str]]]:
    """The keywords of every `provider.complete(...)` / `provider.stream(...)` in the Brain.

    Read from the syntax tree rather than the text: slicing the source at the
    first ")" stopped at `self._system_prompt()`, so only `system` was ever
    compared and an added argument would have gone unnoticed.
    """
    import ast
    from pathlib import Path

    source = Path(llm.__file__).parent.parent / "nlu" / "llm.py"
    calls: dict[str, list[set[str]]] = {}
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "provider"
                and node.func.attr in ("complete", "stream")):
            calls.setdefault(node.func.attr, []).append({k.arg for k in node.keywords})
    return calls


def test_the_brain_call_matches_what_the_brain_sends():
    """If `interpret` grows an argument, this test is the one that fails."""
    calls = _brain_calls()
    assert calls.get("complete"), "found no provider.complete(...) call in nlu/llm.py"
    for passed in calls["complete"]:
        missing = passed - set(BRAIN_CALL)
        assert not missing, f"Brain now passes {missing}; add it to BRAIN_CALL and to every provider"


@pytest.mark.parametrize("name, complete", _every_provider(),
                         ids=lambda v: v if isinstance(v, str) else "")
def test_complete_tolerates_a_keyword_it_has_never_heard_of(name, complete):
    """The general form of the `effort` bug: tomorrow's argument must not be a TypeError."""
    try:
        inspect.signature(complete).bind(**BRAIN_CALL, some_future_option=True)
    except TypeError as exc:
        pytest.fail(f"{name}.complete would go offline on a new keyword: {exc}")


# --- the streamed form of the same call --------------------------------------

#: What `Brain.interpret` adds when it streams.
STREAM_EXTRA = dict(on_event=lambda event: None, cancel=None)


def _every_streamer():
    from jarvis.llm import anthropic_provider, gemini_provider
    from jarvis.llm.openai_compatible import FLAVOURS, make_provider

    found = [(make_provider(f).id, make_provider(f).stream) for f in FLAVOURS]
    found.append(("anthropic", anthropic_provider.PROVIDER.stream))
    found.append(("gemini", gemini_provider.PROVIDER.stream))
    return found


def test_every_provider_can_stream():
    """Not a requirement of the interface — a provider may leave `stream` as None
    — but all six can today, and losing one should be a decision, not a surprise."""
    names = {name for name, stream in _every_streamer() if stream is not None}
    assert names == {p["id"] for p in llm.provider_list()}


@pytest.mark.parametrize("name, stream", _every_streamer(),
                         ids=lambda v: v if isinstance(v, str) else "")
def test_stream_accepts_the_brains_streamed_call(name, stream):
    try:
        inspect.signature(stream).bind(**BRAIN_CALL, **STREAM_EXTRA)
        inspect.signature(stream).bind(**BRAIN_CALL, **STREAM_EXTRA, some_future_option=True)
    except TypeError as exc:
        pytest.fail(f"{name}.stream cannot accept the Brain's call: {exc}")


def test_the_streamed_call_matches_what_the_brain_sends():
    calls = _brain_calls()
    assert calls.get("stream"), "found no provider.stream(...) call in nlu/llm.py"
    for passed in calls["stream"]:
        missing = passed - set(BRAIN_CALL) - set(STREAM_EXTRA)
        assert not missing, f"Brain now streams with {missing}; add it here and to every provider"
