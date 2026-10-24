# -*- coding: utf-8 -*-
"""A model's reply spoken while it is still being written.

What has to hold, beyond "the first sentence plays early":

* nothing is said twice — not by the voice path, not by the HUD path;
* speech yields to action: a tool call ends the model's speech, the held
  sentence is never said, and the tool runs only after the stream is over;
* whatever the turn says next (a confirmation, a skill's reply, "I lost the
  connection") comes after what was already streamed, never before it;
* "stop" and the wake word reach a reply that is still being written.

The model is a script: text deltas, a tool-call signal, and gates the test
opens when it is ready. No network, no audio.
"""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from jarvis.bus import Event, bus
from jarvis.llm.streaming import StreamEvent
from jarvis.nlu import llm as nlu_llm
from jarvis.nlu.llm import Action, BrainResult
from jarvis.permissions import Capability, Risk
from jarvis.skills import load_all, registry
from jarvis.skills.registry import ok, skill

load_all()

TOOL = object()  # in a script: "the model starts calling a tool here"


@skill(
    name="_streamed_confirm_skill",
    description="Stands in for an action that needs a yes first",
    risk=Risk.CRITICAL,
    category="general",
    examples=["do the streamed confirm thing"],
)
def _streamed_confirm_skill() -> object:
    return ok("Done it.")


class _Speaker:
    """Records what is said and how — `speak` (whole) or `stream` — with no audio."""

    name = "fake"
    available = True

    def __init__(self):
        self.said: list[tuple[str, str]] = []
        self.stopped = 0
        self._lock = threading.Lock()

    def speak(self, text, language="en"):
        with self._lock:
            self.said.append(("speak", text))
        return True

    def speak_stream(self, sentences, language="en"):
        for sentence in sentences:
            with self._lock:
                self.said.append(("stream", sentence))
        return True

    def stop(self):
        self.stopped += 1

    def close(self):
        pass

    @property
    def texts(self):
        with self._lock:
            return [text for _, text in self.said]


@pytest.fixture
def engine(monkeypatch):
    """The real orchestrator, with streaming on, a fake voice and a scripted model."""
    from jarvis import net
    from jarvis.orchestrator import orchestrator
    from jarvis.permissions import consent

    monkeypatch.setattr(type(nlu_llm.brain), "available", property(lambda self: True))
    monkeypatch.setattr(nlu_llm.brain.cfg, "stream", True)
    monkeypatch.setattr(net, "is_online", lambda: True)
    monkeypatch.setattr(consent, "allows", lambda capability: True)
    monkeypatch.setattr(orchestrator.cfg.assistant, "mode", "normal")
    speaker = _Speaker()
    monkeypatch.setattr(orchestrator, "speaker", speaker)
    monkeypatch.setattr(orchestrator, "capture", None)

    published: list[dict] = []
    original = bus.publish

    def record(event, **data):
        published.append({"type": event.value, **data})
        original(event, **data)

    monkeypatch.setattr(bus, "publish", record)
    followups: list[float] = []
    monkeypatch.setattr(orchestrator, "_open_followup", lambda: followups.append(time.monotonic()))
    yield SimpleNamespace(orchestrator=orchestrator, speaker=speaker,
                          published=published, followups=followups)
    _settle(orchestrator)


def _settle(orchestrator, timeout=5.0):
    """Wait for the reply's speaking to finish, so nothing leaks into the next test."""
    reply = orchestrator._streaming
    if reply is not None and reply.speech is not None:
        reply.speech.join(timeout)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and any(
            t.name in ("speak", "speak-end", "speak-stream") and t.is_alive()
            for t in threading.enumerate()):
        time.sleep(0.01)


def _model(monkeypatch, script, result):
    """`brain.interpret` that streams `script`. Records whether it was asked to stream."""
    asked: list[bool] = []

    def interpret(text, language="en", context=None, *, on_event=None, cancel=None):
        asked.append(on_event is not None)
        for step in script:
            if isinstance(step, threading.Event):
                # A provider blocked on its socket: the cancel closes it.
                while not step.wait(0.01):
                    if cancel is not None and cancel.cancelled:
                        raise nlu_llm_cancelled(cancel)
            elif step is TOOL:
                on_event(StreamEvent("tool"))
            else:
                on_event(StreamEvent("text", step))
        return result

    monkeypatch.setattr(nlu_llm.brain, "interpret", interpret)
    return asked


def nlu_llm_cancelled(token):
    from jarvis.cancel import Cancelled

    return Cancelled(token.reason or "cancelled")


def _in_background(fn):
    result: dict = {}
    worker = threading.Thread(target=lambda: result.setdefault("value", fn()), daemon=True)
    worker.start()
    return worker, result


def _wait_for(condition, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


_EVEREST = ("The tallest mountain is Everest. ", "It is 8,849 metres high. ")


# --- the point of it ---------------------------------------------------------


def test_the_first_sentence_is_spoken_while_the_model_is_still_writing(engine, monkeypatch):
    gate = threading.Event()
    _model(monkeypatch, [*_EVEREST, gate, "Climbers need a permit."],
           BrainResult(speech="".join(_EVEREST) + "Climbers need a permit."))
    worker, result = _in_background(
        lambda: engine.orchestrator.handle_text("how tall is everest", speak=True))

    assert _wait_for(lambda: engine.speaker.texts), "nothing was said while the model wrote"
    assert worker.is_alive(), "the turn should still be waiting on the model"
    assert engine.speaker.texts == ["The tallest mountain is Everest."]

    gate.set()
    worker.join(5)
    _settle(engine.orchestrator)
    assert engine.speaker.said == [
        ("stream", "The tallest mountain is Everest."),
        ("stream", "It is 8,849 metres high."),
        ("stream", "Climbers need a permit."),
    ], "every sentence exactly once, in order, and only through the stream"
    assert result["value"] == ("The tallest mountain is Everest. It is 8,849 metres high. "
                               "Climbers need a permit.")


def test_the_hud_sees_each_sentence_then_the_whole_reply(engine, monkeypatch):
    _model(monkeypatch, [*_EVEREST], BrainResult(speech="".join(_EVEREST)))
    engine.orchestrator.handle_text("how tall is everest", speak=True)
    _settle(engine.orchestrator)

    deltas = [e for e in engine.published if e["type"] == Event.REPLY_DELTA.value]
    finals = [e for e in engine.published if e["type"] == Event.REPLY.value]
    assert [d["text"] for d in deltas] == ["The tallest mountain is Everest.",
                                           "It is 8,849 metres high."]
    assert len({d["reply_id"] for d in deltas}) == 1
    assert len(finals) == 1 and finals[0]["streamed"] is True
    assert finals[0]["reply_id"] == deltas[0]["reply_id"]
    assert finals[0]["text"] == "The tallest mountain is Everest. It is 8,849 metres high."


def test_deltas_are_kept_out_of_the_replay_history(engine, monkeypatch):
    _model(monkeypatch, [*_EVEREST], BrainResult(speech="".join(_EVEREST)))
    engine.orchestrator.handle_text("how tall is everest", speak=True)
    _settle(engine.orchestrator)
    assert not [e for e in bus.history(200) if e["type"] == Event.REPLY_DELTA.value]


# --- speech yields to action ---------------------------------------------------


def test_a_tool_call_ends_the_models_speech_and_runs_after_the_stream(engine, monkeypatch):
    ran: list[bool] = []

    def execute(name, args, ctx):
        # By the time any tool runs, the model's words are over.
        ran.append(engine.orchestrator._streaming._ended)
        return ok("Opened Google Chrome.")

    monkeypatch.setattr(registry, "execute", execute)
    _model(monkeypatch,
           ["Let me open Chrome for you right away. ", "One moment. ", TOOL, "Opening it now."],
           BrainResult(actions=[Action("open_app", {"app": "chrome"})],
                       speech="Let me open Chrome for you right away. One moment. Opening it now."))

    # Words the offline rules don't recognise, so the model is the one asked.
    reply = engine.orchestrator.handle_text("get the browser thing going for me", speak=True)
    _settle(engine.orchestrator)

    assert ran == [True]
    assert engine.speaker.said == [
        ("stream", "Let me open Chrome for you right away."),
        ("speak", "Opened Google Chrome."),
    ], "the held sentence and anything after the tool call are never said"
    assert reply == "Let me open Chrome for you right away. Opened Google Chrome."


def test_a_confirmation_after_a_preamble_is_asked_after_it_and_promptly(engine, monkeypatch):
    """The prompt must follow the sentence that led up to it, or the microphone,
    waiting for "yes", would hear Jarvis instead — and it must not stall."""
    from jarvis.permissions import gate

    orchestrator = engine.orchestrator
    previous = gate._confirmer
    gate.set_confirmer(orchestrator._confirm_by_voice)
    try:
        _model(monkeypatch,
               ["Okay, I will do the streamed thing for you. ", "Asking first. ", TOOL],
               BrainResult(actions=[Action("_streamed_confirm_skill", {})], speech=""))
        start = time.monotonic()
        worker, result = _in_background(
            lambda: orchestrator.handle_text("do the thing", source="hud", speak=True))
        assert _wait_for(lambda: orchestrator._awaiting_confirmation), "no question was asked"
        orchestrator.answer_confirmation(True)
        worker.join(5)
        elapsed = time.monotonic() - start
    finally:
        gate.set_confirmer(previous)
        orchestrator._awaiting_confirmation = False
    _settle(orchestrator)

    kinds = [kind for kind, _ in engine.speaker.said]
    texts = engine.speaker.texts
    assert texts[0] == "I will do the streamed thing for you."
    assert kinds[0] == "stream" and kinds[1] == "speak", "the prompt came before the preamble"
    assert "Done it." in texts[-1]
    assert elapsed < 3.0, f"a confirmed action after a preamble took {elapsed:.1f}s"


# --- the edges ------------------------------------------------------------------


def test_silent_mode_streams_to_the_screen_only(engine, monkeypatch):
    monkeypatch.setattr(engine.orchestrator.cfg.assistant, "mode", "silent")
    _model(monkeypatch, [*_EVEREST], BrainResult(speech="".join(_EVEREST)))
    engine.orchestrator.handle_text("how tall is everest", speak=True)
    _settle(engine.orchestrator)

    assert engine.speaker.said == []
    deltas = [e for e in engine.published if e["type"] == Event.REPLY_DELTA.value]
    assert deltas and all(d["spoken"] is False for d in deltas)


def test_with_streaming_off_nothing_changes(engine, monkeypatch):
    monkeypatch.setattr(nlu_llm.brain.cfg, "stream", False)
    asked = _model(monkeypatch, [], BrainResult(speech="".join(_EVEREST)))
    engine.orchestrator.handle_text("how tall is everest", speak=True)
    _settle(engine.orchestrator)

    assert asked == [False]
    assert engine.speaker.said == [
        ("speak", "The tallest mountain is Everest. It is 8,849 metres high.")]


def test_the_cli_never_streams(engine, monkeypatch):
    """`--text` prints the reply; a reply that isn't spoken has no reason to stream."""
    asked = _model(monkeypatch, [], BrainResult(speech="Hello."))
    assert engine.orchestrator.handle_text("hello there") == "Hello."
    assert asked == [False] and engine.speaker.said == []


def test_stop_during_the_stream_runs_no_tools_and_says_nothing_more(engine, monkeypatch):
    ran: list[str] = []
    monkeypatch.setattr(registry, "execute",
                        lambda name, args, ctx: (ran.append(name), ok("ran"))[1])
    gate = threading.Event()
    _model(monkeypatch, [*_EVEREST, gate, "More facts.", TOOL],
           BrainResult(actions=[Action("get_time", {})], speech=""))
    orchestrator = engine.orchestrator
    worker, result = _in_background(lambda: orchestrator.handle_text("everest", speak=True))
    try:
        assert _wait_for(lambda: engine.speaker.texts), "the first sentence was never said"
        start = time.monotonic()
        assert orchestrator.handle_text("stop") == "Stopped."
        worker.join(3)
        assert not worker.is_alive(), "the cancelled turn never returned"
        assert time.monotonic() - start < 2.0
    finally:
        gate.set()
    _settle(orchestrator)

    assert ran == [], "a tool ran after the user said stop"
    assert result["value"] == ""
    assert "It is 8,849 metres high." not in engine.speaker.texts


def test_a_connection_lost_mid_reply_says_so_after_what_was_said(engine, monkeypatch):
    from jarvis import net

    failures: list[bool] = []
    monkeypatch.setattr(net, "note_failure", lambda: failures.append(True))
    _model(monkeypatch, ["The first part arrived just fine. ", "Then the li"],
           BrainResult(error="I lost the connection to the model part-way through.",
                       error_kind="network"))
    engine.orchestrator.handle_text("tell me a story", speak=True)
    _settle(engine.orchestrator)

    assert engine.speaker.said == [("stream", "The first part arrived just fine."),
                                   ("speak", "I lost the connection there.")]
    assert failures == [True]


def test_a_refusal_after_spoken_text_adds_nothing(engine, monkeypatch):
    _model(monkeypatch, [*_EVEREST],
           BrainResult(speech="I can't help with that one.", refused=True))
    engine.orchestrator.handle_text("something", speak=True)
    _settle(engine.orchestrator)
    assert engine.speaker.texts == ["The tallest mountain is Everest."]


# --- the voice path ---------------------------------------------------------------


class _Transcriber:
    def __init__(self, text):
        self.text = text

    def transcribe(self, audio, rate, hint=None, short_answer=False):
        return SimpleNamespace(text=self.text, is_empty=False, filtered=False,
                               language="en", language_probability=0.99, confidence=0.9)


def test_a_spoken_question_is_answered_once_and_opens_one_follow_up(engine, monkeypatch):
    orchestrator = engine.orchestrator
    monkeypatch.setattr(orchestrator, "transcriber", _Transcriber("how tall is mount everest"))
    monkeypatch.setattr(orchestrator, "segmenter", None)
    _model(monkeypatch, [*_EVEREST], BrainResult(speech="".join(_EVEREST)))

    noise = (np.random.default_rng(1).standard_normal(16000) * 0.1).astype(np.float32)
    orchestrator._process_utterance(noise)
    _settle(orchestrator)

    assert engine.speaker.said == [("stream", "The tallest mountain is Everest."),
                                   ("stream", "It is 8,849 metres high.")]
    assert len(engine.followups) == 1


# --- barge-in while the model is still writing --------------------------------------


class _Capture:
    running = True

    def poll(self, timeout):
        time.sleep(0.001)
        return np.zeros(512, dtype=np.float32)

    def drain(self):
        pass


class _Wake:
    available = True
    frame_size = 1280

    def triggered(self, frame):
        return True


def test_the_wake_word_cuts_off_a_reply_still_being_written(engine, monkeypatch):
    from jarvis.cancel import control

    orchestrator = engine.orchestrator
    monkeypatch.setattr(orchestrator, "_thread", threading.current_thread())
    monkeypatch.setattr(orchestrator, "capture", _Capture())
    monkeypatch.setattr(orchestrator, "wake", _Wake())
    monkeypatch.setattr(orchestrator, "player",
                        SimpleNamespace(is_playing=True, is_earcon=False,
                                        stop=lambda: None, last_started_at=0.0))

    with control.turn() as token:
        model = threading.Thread(target=lambda: token.wait(5), daemon=True)
        model.start()
        start = time.monotonic()
        orchestrator._await_brain(model, token)
        assert token.cancelled and token.reason == "barge-in"
    assert time.monotonic() - start < 2.0
    assert orchestrator._barge_in is True, "the listen loop would drain the user's words"
    orchestrator._barge_in = False


def test_off_the_listen_thread_the_microphone_is_never_read(engine, monkeypatch):
    """A HUD turn waits on a server thread; reading the mic there splits it with the loop."""
    class _NoMicrophone:
        running = True

        def poll(self, timeout):
            raise AssertionError("a HUD turn read the microphone")

    orchestrator = engine.orchestrator
    monkeypatch.setattr(orchestrator, "capture", _NoMicrophone())
    monkeypatch.setattr(orchestrator, "_thread", None)
    monkeypatch.setattr(orchestrator, "wake", _Wake())
    model = threading.Thread(target=lambda: time.sleep(0.1), daemon=True)
    model.start()
    from jarvis.cancel import CancelToken

    orchestrator._await_brain(model, CancelToken())
    assert not model.is_alive()


# --- the Brain itself ------------------------------------------------------------------


@pytest.fixture
def brain_with(monkeypatch):
    """A fresh Brain over a fake provider. Returns a factory taking complete/stream."""
    from dataclasses import replace

    from jarvis import llm

    before = (llm.selection.provider_id, llm.selection.model, llm.selection._api_key)
    monkeypatch.setattr(type(llm.selection), "available", property(lambda self: True))

    def make(complete, stream=None, streaming=True):
        provider = replace(llm.PROVIDERS["anthropic"], complete=complete, stream=stream)
        monkeypatch.setitem(llm.PROVIDERS, "anthropic", provider)
        cfg = SimpleNamespace(enabled=True, provider="anthropic", model="", effort="low",
                              max_tokens=256, history_turns=6, stream=streaming)
        brain = nlu_llm.Brain(cfg)
        llm.selection.configure("anthropic", "", "test-key")
        return brain

    yield make
    llm.selection.provider_id, llm.selection.model, llm.selection._api_key = before


def _completion(text="", calls=()):
    from jarvis.llm.base import Completion, ToolCall

    return Completion(tool_calls=[ToolCall(*c) for c in calls], text=text)


def test_the_brain_streams_only_when_asked_and_switched_on(brain_with):
    used: list[str] = []

    def complete(**kwargs):
        used.append("complete")
        return _completion("Whole.")

    def stream(*, on_event, cancel=None, **kwargs):
        used.append("stream")
        on_event(StreamEvent("text", "Streamed."))
        return _completion("Streamed.")

    seen = []
    brain = brain_with(complete, stream)
    assert brain.interpret("hi", on_event=seen.append).speech == "Streamed."
    assert brain.interpret("hi").speech == "Whole.", "no sink, no stream"
    assert used == ["stream", "complete"] and seen == [StreamEvent("text", "Streamed.")]

    off = brain_with(complete, stream, streaming=False)
    assert off.interpret("hi", on_event=seen.append).speech == "Whole."


def test_a_provider_that_cannot_stream_answers_whole(brain_with):
    brain = brain_with(lambda **kwargs: _completion("Whole."), stream=None)
    assert brain.can_stream() is False
    assert brain.interpret("hi", on_event=lambda event: None).speech == "Whole."


def test_a_cancelled_stream_is_not_written_into_the_conversation(brain_with):
    from jarvis.cancel import Cancelled, CancelToken

    token = CancelToken()

    def stream(*, on_event, cancel=None, **kwargs):
        on_event(StreamEvent("text", "Half a tho"))
        cancel.cancel("user")
        raise Cancelled("user")

    brain = brain_with(lambda **kwargs: _completion(), stream)
    with pytest.raises(Cancelled):
        brain.interpret("tell me something", on_event=lambda event: None, cancel=token)
    assert brain._history == []


def test_a_model_that_refuses_to_stream_is_asked_again_whole(brain_with):
    """OpenAI refuses to stream its reasoning models for unverified organisations."""
    from jarvis.llm.base import LlmError

    streamed: list[bool] = []

    def stream(*, on_event, cancel=None, **kwargs):
        streamed.append(True)
        raise LlmError("400 organization must be verified to stream this model",
                       "That request was rejected.", "other")

    brain = brain_with(lambda **kwargs: _completion("Whole."), stream)
    assert brain.interpret("hi", on_event=lambda event: None).speech == "Whole."
    assert brain.can_stream() is False, "it should not be tried again this session"
    assert brain.interpret("hi again", on_event=lambda event: None).speech == "Whole."
    assert streamed == [True]


def test_a_stream_that_failed_after_speaking_is_not_asked_again(brain_with):
    """Half the answer was already said; asking again would say it twice."""
    from jarvis.llm.base import LlmError

    def stream(*, on_event, cancel=None, **kwargs):
        on_event(StreamEvent("text", "The first half "))
        raise LlmError("stream ended early", "I lost the connection.", "network")

    brain = brain_with(lambda **kwargs: pytest.fail("asked twice"), stream)
    result = brain.interpret("hi", on_event=lambda event: None)
    assert result.error and result.error_kind == "network"


def test_a_network_failure_is_not_mistaken_for_a_model_that_cannot_stream(brain_with):
    from jarvis.llm.base import LlmError

    def stream(*, on_event, cancel=None, **kwargs):
        raise LlmError("connect timeout", "Couldn't reach Anthropic.", "network")

    brain = brain_with(lambda **kwargs: pytest.fail("a dead network was retried"), stream)
    assert brain.interpret("hi", on_event=lambda event: None).error_kind == "network"
    assert brain.can_stream() is True


def test_a_cancel_that_lands_as_the_stream_ends_still_counts(brain_with):
    from jarvis.cancel import Cancelled, CancelToken

    token = CancelToken()

    def stream(*, on_event, cancel=None, **kwargs):
        cancel.cancel("user")
        return _completion("Finished anyway.")

    brain = brain_with(lambda **kwargs: _completion(), stream)
    with pytest.raises(Cancelled):
        brain.interpret("tell me something", on_event=lambda event: None, cancel=token)
    assert brain._history == []
