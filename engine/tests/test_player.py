# -*- coding: utf-8 -*-
"""One playback session per reply.

Each sentence used to open its own output stream: a device open and close — at
PortAudio's default "high" latency — between every pair of sentences, and a
start time stamped when the stream opened rather than when sound came out.
These tests drive the player against a fake sound device that pulls audio the
way PortAudio's callback does, so no speaker is needed.
"""

import sys
import threading
import time
import types

import numpy as np
import pytest

from jarvis.audio.player import SENTENCE_GAP_SEC, AudioPlayer

RATE = 16000


class _CallbackStop(Exception):
    pass


class _FakeStream:
    """Calls the player's callback for 256-frame buffers until told to stop."""

    instances: list["_FakeStream"] = []

    def __init__(self, *, device=None, samplerate, channels, dtype, callback,
                 finished_callback, latency=None):
        self.samplerate = samplerate
        self.callback = callback
        self.finished_callback = finished_callback
        self.requested_latency = latency
        self.latency = 0.05
        self.written: list[np.ndarray] = []
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        _FakeStream.instances.append(self)

    def start(self):
        def run():
            while not self._stopped.is_set():
                out = np.zeros((256, 1), dtype=np.float32)
                try:
                    self.callback(out, 256, None, None)
                except _CallbackStop:
                    self.written.append(out[:, 0].copy())
                    break
                self.written.append(out[:, 0].copy())
                time.sleep(0.0005)
            self.finished_callback()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stopped.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(1)

    def close(self):
        pass

    @property
    def samples(self) -> np.ndarray:
        return np.concatenate(self.written) if self.written else np.zeros(0, np.float32)


@pytest.fixture
def device(monkeypatch):
    fake = types.SimpleNamespace(OutputStream=_FakeStream, CallbackStop=_CallbackStop)
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    _FakeStream.instances.clear()
    return _FakeStream


def _runs(samples: np.ndarray, value: float) -> np.ndarray:
    return np.flatnonzero(np.isclose(samples, value))


def test_a_reply_plays_through_one_stream_with_a_pause_between_sentences(device):
    player = AudioPlayer()
    player.begin(RATE)
    assert player.enqueue(np.full(800, 0.5, np.float32), RATE)
    assert player.enqueue(np.full(800, -0.5, np.float32), RATE, gap=True)
    player.finish()
    assert player.wait(timeout=3) is True

    assert len(device.instances) == 1, "a new stream per sentence is the old behaviour"
    assert device.instances[0].requested_latency == "low"
    out = device.instances[0].samples
    first, second = _runs(out, 0.5), _runs(out, -0.5)
    assert len(first) == 800 and len(second) == 800
    assert second[0] - first[-1] - 1 >= int(RATE * SENTENCE_GAP_SEC), \
        "sentences ran into each other"


def test_the_gap_while_the_next_sentence_is_synthesised_is_still_playing(device):
    """So the wake word can still cut in between sentences."""
    player = AudioPlayer()
    player.begin(RATE)
    player.enqueue(np.full(400, 0.5, np.float32), RATE)
    time.sleep(0.15)  # the first sentence has long played; the next isn't here yet
    assert player.is_playing
    player.finish()
    assert player.wait(timeout=3)
    assert not player.is_playing


def test_stopping_a_session_interrupts_it_and_refuses_more(device):
    player = AudioPlayer()
    player.begin(RATE)
    player.enqueue(np.full(RATE * 5, 0.5, np.float32), RATE)
    player.stop()
    assert player.wait(timeout=2) is False
    assert player.enqueue(np.full(10, 0.5, np.float32), RATE) is False
    assert not player.is_playing


def test_the_start_is_stamped_when_sound_comes_out_not_when_the_stream_opens(device):
    player = AudioPlayer()
    opened = time.monotonic()
    player.begin(RATE)
    time.sleep(0.08)  # the stream is running, but only silence has played
    assert not player.first_audio.is_set()
    player.enqueue(np.full(400, 0.5, np.float32), RATE)
    assert player.first_audio.wait(2)
    # Sound began after the wait, plus the device's own output latency.
    assert player.last_started_at >= opened + 0.08 + 0.05 - 0.01
    player.finish()
    player.wait(timeout=2)


def test_a_clip_at_another_rate_is_resampled_into_the_session(device):
    player = AudioPlayer()
    player.begin(24000)
    player.enqueue(np.full(1600, 0.5, np.float32), 16000)  # 0.1 s at 16 kHz
    player.finish()
    player.wait(timeout=2)
    assert abs(len(_runs(device.instances[0].samples, 0.5)) - 2400) <= 2


# --- the Edge speaker uses one session ----------------------------------------


class _RecordingPlayer:
    def __init__(self):
        self.calls: list[tuple] = []

    def begin(self, rate):
        self.calls.append(("begin", rate))

    def enqueue(self, audio, rate=None, gap=False):
        self.calls.append(("enqueue", len(audio), gap))
        return True

    def finish(self):
        self.calls.append(("finish",))

    def wait(self, timeout=None):
        self.calls.append(("wait",))
        return True

    def stop(self):
        self.calls.append(("stop",))


def _first_chunk_plays(speaker, player, ok=True, produced=True):
    """Stand in for Edge streaming the first chunk."""

    def stream_first(text, language="en"):
        if produced:
            player.enqueue(np.full(100, 0.1, np.float32), 24000)
        return ok, produced

    speaker._stream_first = stream_first


def test_every_sentence_of_a_reply_goes_into_one_session(monkeypatch):
    from jarvis.tts.edge import EdgeSpeaker

    player = _RecordingPlayer()
    speaker = EdgeSpeaker(player=player)
    _first_chunk_plays(speaker, player)
    monkeypatch.setattr(speaker, "synthesize",
                        lambda text, language="en": (np.full(100, 0.1, np.float32), 24000))
    assert speaker.speak("The battery is at sixty five percent. It is charging now.")

    names = [c[0] for c in player.calls]
    assert names.count("begin") == 1 and names.count("finish") == 1
    gaps = [c[2] for c in player.calls if c[0] == "enqueue"]
    assert gaps == [False, True], "only sentences after the first get a pause"


def test_a_failed_synthesis_still_closes_the_session(monkeypatch):
    """Left open, the player would report "playing" forever and the listen
    loop would treat every frame as a reply in progress."""
    from jarvis.tts.edge import EdgeSpeaker

    player = _RecordingPlayer()
    speaker = EdgeSpeaker(player=player)
    _first_chunk_plays(speaker, player)

    def synth(text, language="en"):
        raise RuntimeError("network went away")

    monkeypatch.setattr(speaker, "synthesize", synth)
    speaker.speak("The battery is at sixty five percent. It is charging now.")
    assert ("finish",) in player.calls


# --- when Edge can't speak ------------------------------------------------------
#
# Edge needs the network and a client token Microsoft rotates; an outdated
# edge-tts gets HTTP 403 on every request. The speaker was chosen once at
# startup, so a reply Edge failed on was simply never heard.


class _Voice:
    name = "windows-voice"

    def __init__(self):
        self.spoken: list[str] = []
        self.stopped = 0

    def speak(self, text, language="en"):
        self.spoken.append(text)
        return True

    def stop(self):
        self.stopped += 1


REPLY = "The battery is at sixty five percent. It is charging now."


def test_a_reply_edge_cannot_say_is_said_by_the_windows_voice(monkeypatch):
    from jarvis.tts.edge import EdgeSpeaker

    voice = _Voice()
    player = _RecordingPlayer()
    speaker = EdgeSpeaker(player=player, fallback=voice)
    _first_chunk_plays(speaker, player, ok=False, produced=False)  # 403: nothing at all

    def refused(text, language="en"):
        raise RuntimeError("403, message='Invalid response status'")

    monkeypatch.setattr(speaker, "synthesize", refused)
    assert speaker.speak(REPLY) is True
    assert voice.spoken == [REPLY]


def test_a_reply_that_fails_part_way_is_finished_by_the_windows_voice(monkeypatch):
    from jarvis.tts.base import chunk_text
    from jarvis.tts.edge import EdgeSpeaker

    voice = _Voice()
    player = _RecordingPlayer()
    speaker = EdgeSpeaker(player=player, fallback=voice)
    chunks = chunk_text(REPLY)
    assert len(chunks) == 2
    _first_chunk_plays(speaker, player)

    def connection_reset(text, language="en"):
        raise RuntimeError("connection reset")

    monkeypatch.setattr(speaker, "synthesize", connection_reset)
    speaker.speak(REPLY)
    assert voice.spoken == [chunks[1]], "only what Edge didn't say is repeated"


def test_a_reply_cut_off_by_the_user_is_not_finished_by_anyone(monkeypatch):
    from jarvis.tts.edge import EdgeSpeaker

    class _BargedIn(_RecordingPlayer):
        def wait(self, timeout=None):
            return False  # the wake word cut it off

    voice = _Voice()
    player = _BargedIn()
    speaker = EdgeSpeaker(player=player, fallback=voice)
    _first_chunk_plays(speaker, player)

    def network_went_away(text, language="en"):
        raise RuntimeError("network went away")

    monkeypatch.setattr(speaker, "synthesize", network_went_away)
    assert speaker.speak(REPLY) is False
    assert voice.spoken == []


def test_the_first_chunk_plays_while_edge_is_still_sending_it(monkeypatch):
    """Real MP3, delivered in network-sized pieces: playback is fed piece by
    piece, Edge's padding never reaches the speaker, and the clip is cached."""
    av = pytest.importorskip("av")
    import io

    from jarvis.tts.edge import EdgeSpeaker

    rate = 24000
    t = np.arange(int(rate * 0.8)) / rate
    signal = np.concatenate((np.zeros(int(rate * 0.3)), 0.5 * np.sin(2 * np.pi * 440 * t),
                             np.zeros(int(rate * 1.0)))).astype(np.float32)
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp3",
                 options={"id3v2_version": "0", "write_xing": "0"}) as container:
        stream = container.add_stream("libmp3lame", rate=rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(signal.reshape(1, -1), format="fltp", layout="mono")
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    mp3 = buf.getvalue()

    class _Collecting(_RecordingPlayer):
        def __init__(self):
            super().__init__()
            self.audio = []

        def enqueue(self, audio, rate=None, gap=False):
            self.audio.append(np.asarray(audio))
            return super().enqueue(audio, rate, gap)

    player = _Collecting()
    speaker = EdgeSpeaker(player=player)

    async def fake_stream(text, voice, on_audio):
        for i in range(0, len(mp3), 700):  # roughly Edge's frame size on the wire
            on_audio(mp3[i:i + 700])

    monkeypatch.setattr(speaker, "_stream_async", fake_stream)
    assert speaker._stream_first("Okay.", "en") == (True, True)
    assert len(player.audio) > 2, "audio should reach the player in pieces, not at the end"
    played = sum(a.size for a in player.audio) / rate
    assert played < 0.8 + 0.2, f"{played:.2f}s played — the second of padding leaked through"
    assert speaker._cached("Okay.", speaker.voice_for("en")) is not None


def test_a_streamed_reply_asks_for_the_next_sentence_only_after_queueing_this_one():
    """Asking for the next sentence can wait on the model; the audio already
    made must be playing meanwhile, not stuck behind that wait."""
    from jarvis.tts.edge import EdgeSpeaker

    order = []

    class _Ordered(_RecordingPlayer):
        def enqueue(self, audio, rate=None, gap=False):
            order.append("enqueue")
            return True

    player = _Ordered()
    speaker = EdgeSpeaker(player=player)

    def stream_first(text, language="en"):
        player.enqueue(None)
        return True, True

    speaker._stream_first = stream_first
    speaker.synthesize = lambda text, language="en": (np.full(10, 0.1, np.float32), 24000)

    def sentences():
        for text in ("First sentence of the answer.", "Second one.", "Third one."):
            order.append("next")
            yield text

    assert speaker.speak_stream(sentences())
    # After the first sentence, every request for more text comes after the
    # previous sentence's audio was queued.
    assert order == ["next", "enqueue", "next", "enqueue", "next", "enqueue", "next"][:len(order)]
    assert order.count("enqueue") == 3


def test_edge_failing_outright_hands_the_whole_reply_to_the_windows_voice():
    from jarvis.tts.edge import EdgeSpeaker

    voice = _Voice()
    player = _RecordingPlayer()
    speaker = EdgeSpeaker(player=player, fallback=voice)
    _first_chunk_plays(speaker, player, ok=False, produced=False)
    speaker.synthesize = lambda text, language="en": (_ for _ in ()).throw(RuntimeError("403"))
    assert speaker.speak_stream(iter(["First sentence of the answer.", "Second one."]))
    assert voice.spoken == ["First sentence of the answer. Second one."]


def test_stopping_edge_also_stops_the_windows_voice():
    from jarvis.tts.edge import EdgeSpeaker

    voice = _Voice()
    EdgeSpeaker(player=_RecordingPlayer(), fallback=voice).stop()
    assert voice.stopped == 1


def test_the_windows_voice_is_stopped_by_the_thread_that_is_speaking():
    """A COM voice belongs to the thread that made it. `stop()` only raises a
    flag; the speaking thread purges its own voice."""
    pytest.importorskip("pythoncom")
    from jarvis.tts.sapi import SVSF_PURGE_BEFORE_SPEAK, SapiSpeaker

    class _FakeSpVoice:
        def __init__(self):
            self.calls: list[tuple] = []

        def Speak(self, text, flags):  # noqa: N802 - COM spelling
            self.calls.append((threading.current_thread().name, text, flags))

        def WaitUntilDone(self, ms):  # noqa: N802
            time.sleep(ms / 1000)
            return False

        def GetVoices(self):  # noqa: N802
            return []

    speaker = SapiSpeaker()
    fake = _FakeSpVoice()
    speaker._ensure_voice = lambda: fake
    result: dict = {}
    worker = threading.Thread(target=lambda: result.setdefault("ok", speaker.speak("hello there")),
                              name="speak", daemon=True)
    worker.start()
    time.sleep(0.25)
    speaker.stop()
    worker.join(timeout=2)
    assert result["ok"] is False
    purges = [c for c in fake.calls if c[2] & SVSF_PURGE_BEFORE_SPEAK]
    assert purges and all(thread == "speak" for thread, _, _ in purges)
