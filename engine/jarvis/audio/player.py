"""Audio playback with barge-in.

Playback is non-blocking by design: the orchestrator keeps reading the
microphone while the assistant is talking, so saying the wake word mid-reply
can cut the speech off immediately. A blocking player would make that
impossible.

A reply of several sentences plays through one *session*: one output stream,
fed sentence by sentence as each is synthesised. Opening a new stream per
sentence put a device open/close — and PortAudio's default "high" output
latency — between every pair of sentences, and stamped the start time when the
stream opened rather than when sound came out.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from .capture import resolve_device

log = logging.getLogger(__name__)

#: Silence between sentences in a session. Edge pads every clip with a second
#: of nothing, `trim_silence` cuts it to a few milliseconds, and the gap between
#: sentences used to come from reopening the device. In one continuous stream
#: it has to be put back on purpose, or the sentences run into each other.
SENTENCE_GAP_SEC = 0.15


class AudioPlayer:
    def __init__(self, device: int | str | None = None) -> None:
        self._device_spec = device
        self._stream = None
        self._stop_flag = threading.Event()
        self._finished = threading.Event()
        self._finished.set()
        self._lock = threading.Lock()
        self.interrupted = False
        self._earcon = False
        #: When the most recent playback became audible, as a monotonic
        #: timestamp: the first callback that wrote real samples, plus the
        #: stream's reported output latency. The speaker synthesises before it
        #: can play anything, so this is the only point that answers "how long
        #: after we decided to reply did the user hear a sound?" — the latency
        #: that is felt, as opposed to how long the reply then took to say.
        self.last_started_at = 0.0
        #: Set once the current playback has produced its first sample.
        self.first_audio = threading.Event()
        # Session state, touched by the audio callback.
        self._session_rate = 0
        self._pending: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        self._no_more = threading.Event()

    @property
    def is_playing(self) -> bool:
        return not self._finished.is_set()

    @property
    def is_earcon(self) -> bool:
        """True while the thing playing is a short cue rather than a reply.

        The listen loop treats these completely differently. A reply that is
        playing can be barged in on and cut off; an acknowledgement is a tenth
        of a second long and exists precisely so the user speaks *next*, so
        cutting it off, or reading it as the assistant talking over itself,
        would both be wrong.
        """
        return self._earcon and self.is_playing

    def _mark_audible(self) -> None:
        """Record the moment sound reaches the speakers. Audio thread; cheap."""
        if self.first_audio.is_set():
            return
        latency = 0.0
        try:
            latency = float(self._stream.latency) if self._stream is not None else 0.0
        except (TypeError, ValueError, AttributeError):
            pass
        self.last_started_at = time.monotonic() + latency
        self.first_audio.set()

    # -- one clip ---------------------------------------------------------------

    def play_earcon(self, audio: np.ndarray, sample_rate: int) -> None:
        """Play a short cue. Non-blocking, and not subject to barge-in."""
        self.play_async(audio, sample_rate, earcon=True)

    def play_async(
        self, audio: np.ndarray, sample_rate: int, earcon: bool = False
    ) -> None:
        """Start playback and return immediately.

        `earcon` is set inside the lock, before the stream starts. Setting it
        afterwards left a window — small, but the listen loop runs every 32 ms —
        in which a cue looked like a reply and got cut off as barge-in.
        """
        import sounddevice as sd

        self.stop()
        audio = np.asarray(audio, dtype=np.float32).ravel()
        if audio.size == 0:
            return

        with self._lock:
            self._stop_flag.clear()
            self._finished.clear()
            self.first_audio.clear()
            self.interrupted = False
            self._earcon = earcon
            position = 0

            def callback(outdata, frames, time_info, status):  # noqa: ANN001
                nonlocal position
                if status:
                    log.debug("Output stream status: %s", status)
                if self._stop_flag.is_set():
                    outdata[:] = 0
                    raise sd.CallbackStop

                chunk = audio[position : position + frames]
                n = chunk.shape[0]
                outdata[:n, 0] = chunk
                if n and position == 0:
                    self._mark_audible()
                if n < frames:
                    outdata[n:, 0] = 0.0
                    position += n
                    raise sd.CallbackStop
                position += frames

            self._stream = sd.OutputStream(
                device=resolve_device(self._device_spec, "output"),
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                latency="low",
                callback=callback,
                finished_callback=self._finished.set,
            )
            self._stream.start()

    def play(self, audio: np.ndarray, sample_rate: int) -> bool:
        self.play_async(audio, sample_rate)
        return self.wait()

    # -- a reply of several parts -------------------------------------------------

    def begin(self, sample_rate: int) -> None:
        """Open one stream for a whole reply. Feed it with `enqueue`.

        `is_playing` is true from here until the last enqueued sample has
        played after `finish()`, so the gaps between sentences — while the next
        one is still being synthesised — remain open to barge-in.
        """
        import sounddevice as sd

        self.stop()
        with self._lock:
            self._stop_flag.clear()
            self._finished.clear()
            self.first_audio.clear()
            self._no_more.clear()
            self.interrupted = False
            self._earcon = False
            self._session_rate = int(sample_rate)
            self._pending = queue.SimpleQueue()
            pending = self._pending
            current = np.zeros(0, dtype=np.float32)
            position = 0

            def callback(outdata, frames, time_info, status):  # noqa: ANN001
                nonlocal current, position
                if status:
                    log.debug("Output stream status: %s", status)
                if self._stop_flag.is_set():
                    outdata[:] = 0
                    raise sd.CallbackStop

                written = 0
                while written < frames:
                    if position >= current.shape[0]:
                        try:
                            current, position = pending.get_nowait(), 0
                        except queue.Empty:
                            break
                        continue
                    take = min(frames - written, current.shape[0] - position)
                    outdata[written:written + take, 0] = current[position:position + take]
                    if not self.first_audio.is_set():
                        self._mark_audible()
                    written += take
                    position += take

                if written < frames:
                    # Ran dry: either the next sentence is still being
                    # synthesised (play silence and wait for it), or the reply
                    # is over (stop).
                    outdata[written:, 0] = 0.0
                    if self._no_more.is_set() and pending.empty():
                        raise sd.CallbackStop

            self._stream = sd.OutputStream(
                device=resolve_device(self._device_spec, "output"),
                samplerate=self._session_rate,
                channels=1,
                dtype="float32",
                latency="low",
                callback=callback,
                finished_callback=self._finished.set,
            )
            self._stream.start()

    def enqueue(self, audio: np.ndarray, sample_rate: int | None = None,
                gap: bool = False) -> bool:
        """Add audio to the open session. False once it has been stopped.

        `gap` puts `SENTENCE_GAP_SEC` of silence in front, for every sentence
        after the first.
        """
        if self._stop_flag.is_set() or self._finished.is_set() or self._no_more.is_set():
            return False
        clip = np.asarray(audio, dtype=np.float32).ravel()
        if sample_rate and sample_rate != self._session_rate and clip.size:
            from .decode import resample

            clip = resample(clip, sample_rate, self._session_rate)
        if gap:
            silence = np.zeros(int(self._session_rate * SENTENCE_GAP_SEC), dtype=np.float32)
            clip = np.concatenate((silence, clip))
        if clip.size:
            self._pending.put(clip)
        return True

    def finish(self) -> None:
        """No more audio is coming; the session ends once what's queued has played."""
        self._no_more.set()

    # -- either kind ----------------------------------------------------------------

    def wait(self, timeout: float | None = None) -> bool:
        """Block until playback ends. Returns False if it was interrupted."""
        self._finished.wait(timeout)
        self._close_stream()
        return not self.interrupted

    def stop(self) -> None:
        """Cut playback off immediately (barge-in)."""
        if self._finished.is_set() and self._stream is None:
            return
        self.interrupted = True
        self._stop_flag.set()
        self._no_more.set()
        self._finished.wait(0.5)
        self._close_stream()

    def _close_stream(self) -> None:
        with self._lock:
            if self._stream is None:
                return
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:  # noqa: BLE001
                log.debug("Error closing output stream: %s", exc)
            finally:
                self._stream = None
                self._finished.set()

    def close(self) -> None:
        self.stop()
