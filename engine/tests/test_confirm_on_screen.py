# -*- coding: utf-8 -*-
"""Answering a confirmation with a click, and who may read the microphone.

A gated command typed in the HUD used to be confirmable only by voice. With the
microphone closed that meant a refusal every time; with it open, the listening
ran on the HUD request's worker thread while the listen loop drained the same
capture queue, so each heard about half of the spoken answer.
"""

import threading
import time

import pytest

from jarvis.permissions import Risk, gate
from jarvis.skills import load_all, registry
from jarvis.skills.registry import SkillContext, ok, skill

load_all()

_ran: list[str] = []


@skill(
    name="_critical_test_skill",
    description="Stands in for a destructive action without performing one",
    risk=Risk.CRITICAL,
    category="general",
    examples=["do the critical test thing"],
)
def _critical_test_skill() -> object:
    _ran.append("ran")
    return ok("Done.")


class _NoMicrophone:
    """Fails the test if anything tries to read audio."""

    running = True

    def blocks(self, timeout=0.5):
        raise AssertionError("a typed turn read the microphone")

    def drain(self):
        pass


@pytest.fixture
def screen_turn(monkeypatch):
    from jarvis.orchestrator import orchestrator

    _ran.clear()
    monkeypatch.setattr(orchestrator, "capture", _NoMicrophone())
    monkeypatch.setattr(orchestrator, "_turn_source", "hud")
    previous = gate._confirmer
    gate.set_confirmer(orchestrator._confirm_by_voice)
    yield orchestrator
    gate.set_confirmer(previous)
    orchestrator._awaiting_confirmation = False


def _execute_in_background():
    result: dict = {}
    worker = threading.Thread(
        target=lambda: result.setdefault(
            "r", registry.execute("_critical_test_skill", {}, SkillContext(source="hud"))),
        daemon=True,
    )
    worker.start()
    return worker, result


def _wait_for_question(orchestrator) -> None:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and not orchestrator._awaiting_confirmation:
        time.sleep(0.01)
    assert orchestrator._awaiting_confirmation, "no question was asked"


def test_a_click_approves_a_critical_action_without_any_audio(screen_turn):
    worker, result = _execute_in_background()
    _wait_for_question(screen_turn)
    assert screen_turn.answer_confirmation(True) is True
    worker.join(timeout=3)
    assert result["r"].ok and _ran == ["ran"]


def test_a_click_can_refuse_too(screen_turn):
    worker, result = _execute_in_background()
    _wait_for_question(screen_turn)
    screen_turn.answer_confirmation(False)
    worker.join(timeout=3)
    assert not result["r"].ok and _ran == []


def test_an_answer_with_no_question_open_is_ignored():
    from jarvis.orchestrator import orchestrator

    assert orchestrator.answer_confirmation(True) is False


def test_only_the_listen_thread_may_listen_for_a_voice_answer(monkeypatch):
    """Even a voice turn: off the listen thread there is a second reader."""
    from jarvis.orchestrator import orchestrator

    monkeypatch.setattr(orchestrator, "capture", _NoMicrophone())
    monkeypatch.setattr(orchestrator, "_turn_source", "voice")
    monkeypatch.setattr(orchestrator, "_thread", None)
    assert orchestrator._may_listen_for_answer() is False
