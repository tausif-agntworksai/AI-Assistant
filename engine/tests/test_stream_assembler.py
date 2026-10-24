# -*- coding: utf-8 -*-
"""Turning a model's streamed text into sentences that can be spoken at once.

The property everything rests on: however the text happens to be chopped into
deltas by the network, the chunks that come out are the same, and nothing is
lost or repeated.
"""

import random

import pytest

from jarvis.reply_stream import SentenceAssembler

REPLY = ("The battery is at sixty five percent and charging. It should be full in "
         "about forty minutes. Version 4.5 of the driver is installed.")


def _run(deltas, **kwargs):
    assembler = SentenceAssembler(**kwargs)
    out = []
    for delta in deltas:
        out += assembler.feed(delta)
    return out + assembler.flush()


def _norm(chunks):
    return " ".join(" ".join(chunks).split())


def test_any_split_into_deltas_gives_the_same_chunks():
    whole = _run([REPLY])
    for cut in range(1, len(REPLY)):
        assert _run([REPLY[:cut], REPLY[cut:]]) == whole, f"split at {cut}"
    rng = random.Random(3)
    for _ in range(50):
        cuts = sorted(rng.sample(range(1, len(REPLY)), 8))
        pieces = [REPLY[a:b] for a, b in zip([0, *cuts], [*cuts, len(REPLY)])]
        assert _run(pieces) == whole


def test_nothing_is_lost_or_repeated():
    assert _norm(_run(list(REPLY))) == _norm([REPLY])


def test_a_sentence_is_held_until_the_next_word_begins():
    """'4.' might be '4.5' — the point is not an ending until a word follows it."""
    assembler = SentenceAssembler(first_min_chars=0)
    assert assembler.feed("Version 4.") == []
    assert assembler.feed("5 is installed. ") == []   # boundary seen, next word not yet
    assert assembler.feed("Done") == ["Version 4.5 is installed."]


def test_a_short_opener_waits_for_more():
    """A first chunk of "Sure." is not worth a synthesis round trip of its own."""
    assembler = SentenceAssembler(first_min_chars=24)
    assert assembler.feed("Sure. ") == []
    assert assembler.feed("The battery is at sixty five percent. Next") == [
        "Sure. The battery is at sixty five percent."]


def test_later_sentences_are_released_one_by_one():
    chunks = _run(["The battery is at sixty five percent. ", "It is charging. ",
                   "Full in forty minutes."])
    assert chunks == ["The battery is at sixty five percent.", "It is charging.",
                      "Full in forty minutes."]


def test_hindi_splits_on_the_danda():
    chunks = _run(["बैटरी पैंसठ प्रतिशत है और चार्ज हो रही है। ", "चालीस मिनट में पूरी भर जाएगी।"])
    assert chunks == ["बैटरी पैंसठ प्रतिशत है और चार्ज हो रही है।", "चालीस मिनट में पूरी भर जाएगी।"]


def test_a_run_on_without_punctuation_is_cut_at_the_cap():
    """Hindi often arrives with no danda at all; waiting for one would mean
    waiting for the whole reply."""
    words = "यह एक बहुत लंबा वाक्य है जिसमें कोई विराम चिह्न नहीं आता " * 8
    assembler = SentenceAssembler(first_max_chars=160, max_chars=220)
    released = assembler.feed(words)
    assert released, "a run-on must not wait for punctuation that never comes"
    assert len(released[0]) <= 160 and all(len(chunk) <= 220 for chunk in released[1:])
    assert _norm(released + assembler.flush()) == _norm([words])


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty_input_produces_nothing(text):
    assert _run([text]) == []
