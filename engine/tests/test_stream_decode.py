# -*- coding: utf-8 -*-
"""Decoding Edge's MP3 as it arrives, and trimming its padding without seeing
the end of the clip first. MP3 is made here with PyAV's own encoder, so no
network is involved."""

import io

import numpy as np
import pytest

av = pytest.importorskip("av")

from jarvis.tts.stream_decode import Mp3Decoder, SilenceGate  # noqa: E402

RATE = 24000


def _tone(seconds, amplitude=0.5):
    t = np.arange(int(RATE * seconds)) / RATE
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _silence(seconds):
    return np.zeros(int(RATE * seconds), dtype=np.float32)


def _mp3(signal, raw=True):
    buf = io.BytesIO()
    options = {"id3v2_version": "0", "write_xing": "0"} if raw else {}
    with av.open(buf, "w", format="mp3", options=options) as container:
        stream = container.add_stream("libmp3lame", rate=RATE, layout="mono")
        frame = av.AudioFrame.from_ndarray(signal.reshape(1, -1), format="fltp", layout="mono")
        frame.sample_rate = RATE
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


@pytest.mark.parametrize("raw", [True, False])
def test_audio_is_available_from_the_first_chunk_and_none_is_lost(raw):
    signal = np.concatenate((_silence(0.2), _tone(1.0), _silence(0.3)))
    data = _mp3(signal, raw=raw)
    decoder = Mp3Decoder(RATE)
    parts = [decoder.feed(data[i:i + 517]) for i in range(0, len(data), 517)]
    parts.append(decoder.finish())
    assert parts[0].size > 0, "the first network frame should already play"
    total = sum(p.size for p in parts)
    # Within one MP3 frame's encoder delay of the original length.
    assert abs(total - signal.size) <= 2 * 1152


def test_leading_and_trailing_padding_go_but_a_pause_inside_stays():
    gate = SilenceGate(RATE)
    pause = 0.2
    stream = [_silence(0.5), _tone(0.4), _silence(pause), _tone(0.4), _silence(1.0)]
    out = [gate.push(chunk) for chunk in stream] + [gate.finish()]
    audio = np.concatenate([o for o in out if o.size])
    expected = 0.4 + pause + 0.4 + 2 * 0.03  # speech, the pause, both pads
    assert abs(audio.size / RATE - expected) < 0.02


def test_the_end_of_the_stream_is_not_played_as_silence():
    """The padding Edge appends must never reach the speaker."""
    gate = SilenceGate(RATE)
    gate.push(_tone(0.3))
    held = gate.push(_silence(1.0))
    assert held.size == 0, "quiet audio is held until sound proves it a pause"
    assert gate.finish().size == int(RATE * 0.03)


def test_pure_silence_produces_nothing():
    gate = SilenceGate(RATE)
    assert gate.push(_silence(0.5)).size == 0
    assert gate.finish().size == 0
