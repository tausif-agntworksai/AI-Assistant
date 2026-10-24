# -*- coding: utf-8 -*-
"""The semantic end-of-turn check, and the promise that it only ever ends a
turn *sooner* than the silence window would.

The model itself isn't loaded here — a stub session and scripted detectors
stand in for it — but the preprocessing is checked against what the model's
own reference code does: keep the last 8 s, pad at the start, normalise the
padded window, 80×800 Whisper log-mel.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from jarvis.audio import turn
from jarvis.audio.vad import SILERO_FRAME, SegmentResult, SpeechSegmenter

RATE = 16000
FRAME_MS = 1000.0 * SILERO_FRAME / RATE


# --- preprocessing -------------------------------------------------------------


def test_short_audio_is_padded_at_the_start_so_its_end_stays_at_the_end():
    audio = np.linspace(-0.5, 0.5, RATE, dtype=np.float32)  # one second
    window = turn.prepare(audio)
    assert window.shape == (turn.WINDOW,)
    # The padded zeros come first: the opening of the window is constant.
    assert np.allclose(window[: turn.WINDOW - RATE], window[0])
    assert not np.allclose(window[-RATE:], window[0])


def test_long_audio_keeps_the_last_eight_seconds():
    audio = np.concatenate((np.full(RATE * 4, 0.9, np.float32),
                            np.random.default_rng(0).standard_normal(turn.WINDOW).astype(np.float32)))
    window = turn.prepare(audio)
    assert window.shape == (turn.WINDOW,)
    expected = audio[-turn.WINDOW:]
    expected = (expected - expected.mean()) / np.sqrt(expected.var() + 1e-7)
    assert np.allclose(window, expected, atol=1e-5)


def test_the_window_is_normalised_exactly_as_the_reference_does():
    """`zero_mean_unit_var_norm` over the whole padded window, epsilon included.

    The epsilon is not negligible on a quiet laptop microphone — it pulls the
    deviation below 1 — so the test pins the formula, not an idealised 1.0.
    """
    audio = np.random.default_rng(1).standard_normal(RATE * 3).astype(np.float32) * 0.01
    window = turn.prepare(audio)
    padded = np.concatenate((np.zeros(turn.WINDOW - audio.size, np.float32), audio))
    expected = (padded - padded.mean()) / np.sqrt(padded.var() + 1e-7)
    assert abs(float(window.mean())) < 1e-4
    assert np.allclose(window, expected, atol=1e-5)


def _smart_turn_without_a_model(outputs):
    from faster_whisper.feature_extractor import FeatureExtractor

    seen = {}

    class _Session:
        def run(self, _names, feeds):
            seen.update(feeds)
            return outputs

    detector = object.__new__(turn.SmartTurn)
    detector._session = _Session()
    detector._input = "input_features"
    detector._features = FeatureExtractor(feature_size=80, sampling_rate=RATE,
                                          chunk_length=turn.WINDOW_SEC)
    return detector, seen


def test_the_model_is_fed_one_window_of_80_by_800():
    detector, seen = _smart_turn_without_a_model([np.array([[0.83]], np.float32)])
    probability = detector.probability(np.zeros(RATE * 2, np.float32))
    assert seen["input_features"].shape == (1, 80, 800)
    assert seen["input_features"].dtype == np.float32
    assert probability == pytest.approx(0.83)


def test_no_detector_is_built_unless_asked_for():
    assert turn.create_turn_detector("none") is None


def test_a_detector_that_cannot_load_degrades_to_silence(monkeypatch):
    def broken():
        raise OSError("no network")

    monkeypatch.setattr(turn, "ensure_model", broken)
    assert turn.create_turn_detector("smart_turn") is None


# --- in the segmenter ---------------------------------------------------------


class _ScriptedVad:
    frame_size = SILERO_FRAME

    def __init__(self, probs):
        self._probs, self._i = list(probs), 0

    def probability(self, _frame):
        p = self._probs[min(self._i, len(self._probs) - 1)]
        self._i += 1
        return p

    def reset(self):
        self._i = 0


class _Detector:
    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def probability(self, audio):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _run(detector, speech_ms=800, silence_ms=2000):
    speech = int(speech_ms / FRAME_MS)
    silence = int(silence_ms / FRAME_MS)
    vad = _ScriptedVad([0.9] * speech + [0.0] * silence)
    seg = SpeechSegmenter(vad, sample_rate=RATE, threshold=0.5, silence_ms=650,
                          patience_silence_ms=1300, min_speech_ms=200,
                          turn_detector=detector, turn_probe_ms=200, turn_threshold=0.5)
    seg.reset()
    frame = np.zeros(SILERO_FRAME, np.float32)
    for index in range(speech + silence):
        result = seg.push(frame)
        if result not in (SegmentResult.WAITING, SegmentResult.SPEAKING):
            return result, index - speech + 1, seg  # silent frames it took to end
    return None, None, seg


def test_finished_speech_ends_at_the_probe_not_the_silence_window():
    result, silent_frames, seg = _run(_Detector(0.9))
    assert result is SegmentResult.COMPLETE and seg.ended_by == "turn"
    assert silent_frames == seg.turn_probe_frames
    assert seg.endpoint_ms < 650


def test_still_talking_leaves_the_silence_window_in_charge():
    result, silent_frames, seg = _run(_Detector(0.1))
    assert result is SegmentResult.COMPLETE and seg.ended_by == "silence"
    assert silent_frames == seg.silence_frames


def test_it_never_ends_a_turn_later_than_today():
    """Whatever the detector says, the silence window still ends the turn."""
    for answer in (0.0, 0.49, 0.5, 0.51, 1.0):
        _, with_detector, _ = _run(_Detector(answer))
        _, without, _ = _run(None)
        assert with_detector <= without


def test_it_is_asked_once_per_pause():
    detector = _Detector(0.1)
    _run(detector)
    assert detector.calls == 1


def test_a_failing_detector_falls_back_to_silence():
    result, silent_frames, seg = _run(_Detector(RuntimeError("model crashed")))
    assert result is SegmentResult.COMPLETE and seg.ended_by == "silence"
    assert seg.turn_detector is None


def test_a_blip_is_never_called_a_finished_turn():
    """Below the minimum speech, nothing is asked: it is a cough, not a command."""
    detector = _Detector(0.99)
    _run(detector, speech_ms=100)
    assert detector.calls == 0
