# -*- coding: utf-8 -*-
"""Looking at the screen: consent first, one named window, never kept.

The capture is faked — what matters here is everything around it: the
question names the window and where the picture is going; nothing is captured
until the user says yes; the permission, the internet permission and the mode
are all checked before anything is asked; the HUD's chip is up exactly while
the request runs; and neither the picture nor the window's title outlives the
answer — not in the conversation, not in the audit log.
"""

import sys

import numpy as np
import pytest

from jarvis.bus import Event, bus
from jarvis.llm.base import classify, image_block
from jarvis.nlu.llm import BrainResult
from jarvis.nlu.rules import route
from jarvis.permissions import Capability, gate
from jarvis.skills import load_all, registry
from jarvis.skills.registry import SkillContext

load_all()


# --- the words ------------------------------------------------------------------


@pytest.mark.parametrize("said", [
    "look at my screen", "check my screen", "read this window", "what's on my screen?",
    "screen pe kya hai", "स्क्रीन पे क्या है", "screen dekho", "screen dikhao",
    "whats on the screen",
])
def test_screen_questions_reach_the_screen(said):
    assert route(said, threshold=70.0).skill == "look_at_screen"


@pytest.mark.parametrize("said, skill", [
    ("lock the screen", "lock_screen"), ("take a screenshot", "take_screenshot"),
    ("close this window", "close_window"),
])
def test_screen_commands_keep_their_meaning(said, skill):
    assert route(said, threshold=70.0).skill == skill


# --- one picture, in each provider's dialect ------------------------------------------


_BLOCK = image_block(b"\xff\xd8jpeg-bytes", "image/jpeg")


def test_openai_gets_a_data_url_and_plain_messages_are_untouched():
    from jarvis.llm.openai_compatible import _to_openai_messages

    plain = {"role": "user", "content": "hello"}
    converted = _to_openai_messages([plain, {"role": "user", "content": [
        _BLOCK, {"type": "text", "text": "what is this?"}]}])
    assert converted[0] is plain
    parts = converted[1]["content"]
    assert parts[0]["type"] == "image_url"
    assert parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert parts[1] == {"type": "text", "text": "what is this?"}


def test_gemini_gets_inline_data_rather_than_a_stringified_dict():
    from jarvis.llm.gemini_provider import _to_gemini_messages

    converted = _to_gemini_messages([{"role": "user", "content": [
        _BLOCK, {"type": "text", "text": "what is this?"}]}])
    parts = converted[0]["parts"]
    assert parts[0]["inline_data"]["mime_type"] == "image/jpeg"
    assert parts[0]["inline_data"]["data"] == _BLOCK["source"]["data"]
    assert parts[1] == {"text": "what is this?"}
    assert "source" not in repr(parts), "the picture was sent as text"


@pytest.mark.parametrize("raw", [
    "Invalid content type. image_url is only supported by certain models.",
    "messages[0].content must be a string",
    "unknown variant `image_url`, expected `text`",
])
def test_a_model_that_cannot_see_says_pick_another_model(raw):
    kind, friendly = classify(400, raw)
    assert kind == "model" and "vision-capable" in friendly


# --- the skill ---------------------------------------------------------------------------


class _Screen:
    """Stands in for `jarvis.screen`: records what was captured."""

    def __init__(self, window=None):
        self.window = window
        self.captured: list[object] = []

    def target_window(self, excluded=None):
        return self.window

    def capture_window(self, hwnd):
        self.captured.append(hwnd)
        return np.zeros((10, 10, 3), dtype=np.uint8)

    def capture_screen(self):
        self.captured.append("whole screen")
        return np.zeros((10, 10, 3), dtype=np.uint8)

    @staticmethod
    def encode(image, max_edge=1568):
        return b"\xff\xd8fake", "image/jpeg"


_OUTLOOK = {"hwnd": 4242, "title": "Inbox – Outlook", "pid": 1234}


@pytest.fixture
def looking(monkeypatch):
    """Consent granted, a key set, a fake screen, a fake model, a recorded bus."""
    import jarvis
    from jarvis import net
    from jarvis.nlu import llm as nlu_llm
    from jarvis.permissions import consent

    fake = _Screen(_OUTLOOK)
    monkeypatch.setattr(jarvis, "screen", fake, raising=False)
    monkeypatch.setitem(sys.modules, "jarvis.screen", fake)
    monkeypatch.setattr(consent, "allows", lambda capability: True)
    monkeypatch.setattr(net, "is_online", lambda: True)
    monkeypatch.setattr(type(nlu_llm.brain), "available", property(lambda self: True))

    asked_model: list[tuple] = []

    def ask_about_image(question, image, media_type, language="en"):
        asked_model.append((question, image, media_type))
        return BrainResult(speech="It says the disk is full.")

    monkeypatch.setattr(nlu_llm.brain, "ask_about_image", ask_about_image)

    published: list[dict] = []
    original = bus.publish
    monkeypatch.setattr(bus, "publish",
                        lambda event, **data: (published.append({"type": event.value, **data}),
                                               original(event, **data)))
    prompts: list[str] = []
    answer = {"yes": True}
    previous = gate._confirmer
    gate.set_confirmer(lambda en, hi, risk: (prompts.append(en), answer["yes"])[1])
    yield fake, asked_model, published, prompts, answer
    gate.set_confirmer(previous)


def _look(question="what does this error mean", **kwargs):
    return registry.execute("look_at_screen", {"question": question, **kwargs},
                            SkillContext(transcript=question))


def test_the_question_names_the_window_and_where_the_picture_goes(looking):
    from jarvis import llm

    screen, asked_model, published, prompts, _ = looking
    result = _look()
    label = llm.selection.provider.label
    assert prompts == [f"Send a picture of “Inbox – Outlook” to {label} to answer that?"]
    assert screen.captured == [4242], "the confirmed window, by handle"
    assert asked_model and asked_model[0][0] == "what does this error mean"
    assert result.ok and result.text("en") == "It says the disk is full."


def test_the_chip_is_up_exactly_while_the_request_runs(looking):
    _, _, published, _, _ = looking
    _look()
    shares = [e for e in published if e["type"] == Event.SCREEN_SHARE.value]
    assert [(e["active"], e["target"]) for e in shares] == [
        (True, "Inbox – Outlook"), (False, "Inbox – Outlook")]


def test_saying_no_captures_nothing(looking):
    screen, asked_model, _, _, answer = looking
    answer["yes"] = False
    assert not _look().ok
    assert screen.captured == [] and asked_model == []


def test_with_no_window_to_name_it_offers_the_whole_screen(looking):
    screen, _, _, prompts, _ = looking
    screen.window = None
    _look()
    assert "whole screen" in prompts[0]
    assert screen.captured == ["whole screen"]


def test_without_the_permission_nothing_is_asked_or_captured(looking, monkeypatch):
    from jarvis.permissions import consent

    screen, asked_model, _, prompts, _ = looking
    monkeypatch.setattr(consent, "allows",
                        lambda capability: capability is not Capability.SCREEN_VISION)
    result = _look()
    assert not result.ok and "permission" in result.text("en")
    assert prompts == [] and screen.captured == []


def test_without_internet_permission_nothing_is_asked(looking, monkeypatch):
    from jarvis.permissions import consent

    screen, _, _, prompts, _ = looking
    monkeypatch.setattr(consent, "allows",
                        lambda capability: capability is not Capability.NETWORK)
    assert not _look().ok
    assert prompts == [] and screen.captured == []


def test_an_offline_mode_refuses_before_asking(looking, monkeypatch):
    from jarvis.config import settings

    screen, _, _, prompts, _ = looking
    monkeypatch.setattr(settings.assistant, "mode", "fast")
    result = _look()
    assert not result.ok and "fast mode" in result.text("en")
    assert prompts == [] and screen.captured == []


def test_the_audit_log_keeps_the_question_but_not_the_window_or_the_answer(looking, monkeypatch):
    rows: list[dict] = []
    module = sys.modules["jarvis.skills.registry"]
    monkeypatch.setattr(module, "audit",
                        lambda action, **fields: rows.append({"action": action, **fields}))
    _look()
    assert rows[-1]["args"]["question"] == "what does this error mean"
    written = repr(rows)
    assert "Outlook" not in written and "disk is full" not in written


def test_the_model_cannot_aim_the_camera(looking):
    """A window handle is not an argument: what is captured is what was confirmed."""
    screen, _, _, _, _ = looking
    _look(window=999, hwnd=999)
    assert screen.captured == [4242]


# --- the brain's side: no tools, no history --------------------------------------------------


def test_a_picture_never_enters_the_conversation(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from jarvis import llm
    from jarvis.llm.base import Completion
    from jarvis.nlu.llm import Brain

    sent: list[dict] = []

    def complete(**kwargs):
        sent.append(kwargs)
        return Completion(text="It says the disk is full.")

    before = (llm.selection.provider_id, llm.selection.model, llm.selection._api_key)
    monkeypatch.setitem(llm.PROVIDERS, "anthropic",
                        replace(llm.PROVIDERS["anthropic"], complete=complete))
    monkeypatch.setattr(type(llm.selection), "available", property(lambda self: True))
    try:
        brain = Brain(SimpleNamespace(enabled=True, provider="anthropic", model="",
                                      effort="low", max_tokens=256, history_turns=6))
        llm.selection.configure("anthropic", "", "test-key")
        result = brain.ask_about_image("what is this?", b"\xff\xd8fake", "image/jpeg")
    finally:
        llm.selection.provider_id, llm.selection.model, llm.selection._api_key = before

    assert result.speech == "It says the disk is full."
    assert brain._history == []
    assert sent[0]["tools"] == []
    content = sent[0]["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/jpeg"
    assert content[1]["text"].endswith("what is this?")
