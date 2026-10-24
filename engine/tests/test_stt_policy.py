# -*- coding: utf-8 -*-
"""When the slow second pass is skipped.

Replayed on 212 logged utterances that ran both passes: wherever the fast pass
hit a regex rule for a skill with only closed parameters, the accurate pass
never chose a different skill or argument. Those — and only those, plus an app
name the index is certain of — keep the fast transcript. These tests pin the
rule down so it can't quietly widen to open text, where the passes disagreed.
"""

import numpy as np
import pytest

from jarvis.nlu.rules import route
from jarvis.skills import load_all, registry
from jarvis.stt import policy
from jarvis.stt.base import Transcriber, Transcript
from jarvis.stt.tiered import TieredTranscriber

load_all()
RATE = 16000
CLIP = np.full(RATE, 0.05, dtype=np.float32)


@pytest.mark.parametrize("skill, closed", [
    ("get_battery", True),      # no parameters
    ("set_volume", True),       # a number
    ("sleep_pc", True),
    ("send_message", False),    # a message body reaches another person
    ("open_app", False),        # an app name is open text...
    ("web_search", False),
])
def test_which_skills_take_only_closed_parameters(skill, closed):
    assert policy.closed_parameters(registry.get(skill)) is closed


def test_a_closed_rule_hit_keeps_the_fast_pass():
    intent = route("volume pachaas kar do")
    assert intent is not None and intent.matched_by == "rule"
    assert policy.fast_pass_is_enough(intent)


def test_open_text_always_gets_the_second_opinion():
    assert not policy.fast_pass_is_enough(route("say hi to sana"))
    assert not policy.fast_pass_is_enough(None)


def test_a_fuzzy_example_match_is_not_enough():
    """A fuzzy hit on a weak transcript is a guess; only a rule hit counts."""
    from jarvis.nlu.rules import Intent

    assert not policy.fast_pass_is_enough(Intent("get_battery", matched_by="example"))


def test_an_app_name_is_enough_only_when_the_index_is_certain(monkeypatch):
    """...unless the app index is sure which program it is."""
    intent = route("chrome kholo")
    assert intent is not None and intent.skill == "open_app"
    monkeypatch.setattr(policy, "app_is_certain", lambda name: True)
    assert policy.fast_pass_is_enough(intent)
    monkeypatch.setattr(policy, "app_is_certain", lambda name: False)
    assert not policy.fast_pass_is_enough(intent)


# --- in the orchestrator ------------------------------------------------------


class _Fake(Transcriber):
    def __init__(self, text, confidence):
        self.text, self.calls = text, 0
        self.avg_logprob = float(np.log(confidence))

    def transcribe(self, audio, sample_rate=RATE, *, short_answer=False, hint=None):
        self.calls += 1
        return Transcript(text=self.text, avg_logprob=self.avg_logprob)


def _tiered(fast_text, accurate_text="something else entirely"):
    fast, accurate = _Fake(fast_text, 0.3), _Fake(accurate_text, 0.31)
    tiered = TieredTranscriber(fast, accurate, min_confidence=0.62)
    tiered._warming = True
    return tiered, accurate


def test_a_recognised_closed_command_is_decoded_once(monkeypatch):
    from jarvis.orchestrator import orchestrator

    tiered, accurate = _tiered("volume pachaas kar do")
    monkeypatch.setattr(orchestrator, "transcriber", tiered)
    monkeypatch.setattr(orchestrator.cfg.stt, "escalation", "route")
    transcript, fast_only = orchestrator._transcribe_routed(CLIP, hint=None)
    assert transcript.text == "volume pachaas kar do" and fast_only
    assert accurate.calls == 0


def test_anything_else_is_decided_exactly_as_before(monkeypatch):
    from jarvis.orchestrator import orchestrator

    tiered, accurate = _tiered("mausam ke baare mein kuch batao yaar")
    monkeypatch.setattr(orchestrator, "transcriber", tiered)
    monkeypatch.setattr(orchestrator.cfg.stt, "escalation", "route")
    _, fast_only = orchestrator._transcribe_routed(CLIP, hint=None)
    assert not fast_only and accurate.calls == 1


def test_confidence_mode_is_the_old_behaviour(monkeypatch):
    from jarvis.orchestrator import orchestrator

    tiered, accurate = _tiered("volume pachaas kar do")
    monkeypatch.setattr(orchestrator, "transcriber", tiered)
    monkeypatch.setattr(orchestrator.cfg.stt, "escalation", "confidence")
    _, fast_only = orchestrator._transcribe_routed(CLIP, hint=None)
    assert not fast_only and accurate.calls == 1
