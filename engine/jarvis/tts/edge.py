"""Neural TTS via Microsoft Edge voices.

This is the default because the machine has no Hindi SAPI voice installed —
Windows literally cannot pronounce Hindi out of the box here. Edge TTS is free,
needs no key, and provides natural hi-IN and en-IN voices.

It does need internet. `SapiSpeaker` covers English offline.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

import numpy as np

from ..audio.decode import decode_audio
from ..audio.player import AudioPlayer
from .base import Speaker, chunk_text
from .stream_decode import EDGE_RATE, Mp3Decoder, SilenceGate

log = logging.getLogger(__name__)

# Short acknowledgements are spoken constantly; caching them removes a network
# round-trip from the most latency-sensitive replies.
_CACHE_MAX_CHARS = 60
_CACHE_MAX_ENTRIES = 64


class _Interrupted(Exception):
    """The player refused more audio: the reply was cut off mid-stream."""


def trim_silence(audio: np.ndarray, rate: int, pad_ms: int = 30) -> np.ndarray:
    """Strip the silence Edge pads onto every clip.

    Measured on this voice: "Mm-hmm?" comes back as 1.78 s of audio holding
    0.58 s of speech — a full second of trailing nothing. For a wake-word
    acknowledgement that silence is dead time before the microphone opens, and
    on ordinary replies it is a pause before the assistant will take the next
    instruction. Only the ends are touched, so pauses between sentences stay.
    """
    if audio.size == 0:
        return audio

    peak = float(np.abs(audio).max())
    if peak <= 0.0:
        return audio

    loud = np.flatnonzero(np.abs(audio) > peak * 0.02)
    if loud.size == 0:
        return audio

    pad = int(rate * pad_ms / 1000)
    start = max(0, int(loud[0]) - pad)
    end = min(audio.shape[0], int(loud[-1]) + pad)
    return audio[start:end]


class EdgeSpeaker(Speaker):
    name = "edge-tts"
    available = True

    def __init__(
        self,
        voice_hi: str = "hi-IN-SwaraNeural",
        voice_en: str = "en-IN-NeerjaExpressiveNeural",
        rate: str = "-4%",
        volume: str = "+0%",
        pitch: str = "+3Hz",
        player: AudioPlayer | None = None,
        fallback: Speaker | None = None,
    ) -> None:
        self.voice_hi = voice_hi
        self.voice_en = voice_en
        self.rate = rate
        self.volume = volume
        self.pitch = pitch
        self.player = player or AudioPlayer()
        #: Speaks whatever Edge couldn't — the Windows voice. Edge needs the
        #: network *and* a client token Microsoft rotates (an outdated
        #: edge-tts gets HTTP 403), and without this a failed synthesis was a
        #: silent reply.
        self.fallback = fallback
        self._cache: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
        self._cache_lock = threading.Lock()
        self._cancel = threading.Event()

    def voice_for(self, language: str) -> str:
        return self.voice_hi if (language or "").lower().startswith("hi") else self.voice_en

    # -- synthesis ----------------------------------------------------------

    def _communicate(self, text: str, voice: str):
        import edge_tts

        return edge_tts.Communicate(
            text, voice, rate=self.rate, volume=self.volume, pitch=self.pitch
        )

    async def _synth_async(self, text: str, voice: str) -> bytes:
        buf = bytearray()
        async for chunk in self._communicate(text, voice).stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    async def _stream_async(self, text: str, voice: str, on_audio) -> None:
        async for chunk in self._communicate(text, voice).stream():
            if self._cancel.is_set():
                return
            if chunk["type"] == "audio":
                on_audio(chunk["data"])

    def _cached(self, text: str, voice: str) -> tuple[np.ndarray, int] | None:
        key = (text, voice)
        with self._cache_lock:
            cached = self._cache.pop(key, None)
            if cached is not None:
                # Re-insert so eviction is least-recently-used rather than
                # first-in. The wake-word replies are cached at startup, so a
                # first-in policy would evict exactly the phrases that must
                # stay instant as soon as 64 other short replies accumulated.
                self._cache[key] = cached
            return cached

    def _remember(self, text: str, voice: str, audio: np.ndarray, rate: int) -> None:
        if len(text) > _CACHE_MAX_CHARS:
            return
        with self._cache_lock:
            if len(self._cache) >= _CACHE_MAX_ENTRIES:
                self._cache.pop(next(iter(self._cache)))
            self._cache[(text, voice)] = (audio, rate)

    def synthesize(self, text: str, language: str = "en") -> tuple[np.ndarray, int]:
        text = text.strip()
        if not text:
            return np.zeros(0, dtype=np.float32), EDGE_RATE

        voice = self.voice_for(language)
        cached = self._cached(text, voice)
        if cached is not None:
            return cached

        mp3 = asyncio.run(self._synth_async(text, voice))
        audio, rate = decode_audio(mp3)
        audio = trim_silence(audio, rate)
        self._remember(text, voice, audio, rate)
        return audio, rate

    def _stream_first(self, text: str, language: str) -> tuple[bool, bool]:
        """Play a chunk while Edge is still making it. Returns (finished, any played).

        The reply's first sound used to wait for every syllable of its first
        sentence to be synthesised and downloaded. Frames are decoded as they
        arrive instead; `SilenceGate` drops Edge's leading padding and holds
        back quiet stretches until sound proves them a pause, so the padding
        at the end is never played.
        """
        text = text.strip()
        voice = self.voice_for(language)
        cached = self._cached(text, voice)
        if cached is not None:
            audio, rate = cached
            if not audio.size:
                return True, False
            return self.player.enqueue(audio, rate), True

        decoder, gate = Mp3Decoder(EDGE_RATE), SilenceGate(EDGE_RATE)
        kept: list[np.ndarray] = []

        def deliver(pcm: np.ndarray) -> None:
            ready = gate.push(pcm)
            if ready.size:
                if not self.player.enqueue(ready, EDGE_RATE):
                    raise _Interrupted
                kept.append(ready)

        try:
            asyncio.run(self._stream_async(text, voice, lambda data: deliver(decoder.feed(data))))
            if self._cancel.is_set():
                return False, bool(kept)
            deliver(decoder.finish())
            tail = gate.finish()
            if tail.size:
                if not self.player.enqueue(tail, EDGE_RATE):
                    return False, True
                kept.append(tail)
        except _Interrupted:
            return False, True
        except Exception as exc:  # noqa: BLE001
            log.warning("TTS synthesis failed: %s", exc)
            return False, bool(kept)
        if not kept:
            log.warning("Edge returned no audio for %r", text[:40])
            return False, False
        self._remember(text, voice, np.concatenate(kept), EDGE_RATE)
        return True, True

    # -- playback -----------------------------------------------------------

    def speak(self, text: str, language: str = "en") -> bool:
        """Speak `text`, synthesizing the next chunk while the current one plays.

        Every chunk goes into one playback session, so there is no device
        reopened between sentences; the first chunk plays while Edge is still
        making it, and each later one is synthesised while the one before it
        plays.
        """
        chunks = chunk_text(text)
        if not chunks:
            return True
        log.info("Speaking (%s, %d chunk(s)): %s", self.voice_for(language), len(chunks),
                 text[:80] + ("..." if len(text) > 80 else ""))
        return self._speak_chunks(iter(chunks), language)

    def speak_stream(self, sentences: Iterator[str], language: str = "en") -> bool:
        """Speak sentences as they arrive — a model reply still being written."""
        return self._speak_chunks(iter(sentences), language)

    def _speak_chunks(self, chunks: Iterator[str], language: str) -> bool:
        self._cancel.clear()
        first = next(chunks, None)
        if first is None:
            return True

        unspoken: list[str] = []
        self.player.begin(EDGE_RATE)
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts") as pool:
                finished, produced = self._stream_first(first, language)
                if self._cancel.is_set():
                    return False
                if not finished:
                    # Edge failed on the first chunk. Whatever it didn't say,
                    # the fallback will.
                    unspoken = ([] if produced else [first]) + list(chunks)
                else:
                    current = next(chunks, None)
                    pending = (pool.submit(self.synthesize, current, language)
                               if current is not None else None)
                    while pending is not None:
                        try:
                            audio, rate = pending.result(timeout=30)
                        except Exception as exc:  # noqa: BLE001
                            log.warning("TTS synthesis failed: %s", exc)
                            unspoken = [current] + list(chunks)
                            break
                        if self._cancel.is_set():
                            return False
                        # Queued before asking for the next chunk: with a
                        # streamed reply, asking can wait on the model, and the
                        # audio already made must be playing meanwhile.
                        if audio.size and not self.player.enqueue(audio, rate, gap=True):
                            return False  # barge-in
                        current = next(chunks, None)
                        pending = (pool.submit(self.synthesize, current, language)
                                   if current is not None else None)
        finally:
            # Always closed, so a failed synthesis can't leave the player
            # "playing" forever — the listen loop treats that as a reply in
            # progress and would never listen normally again.
            self.player.finish()

        played = self.player.wait()
        if not unspoken:
            return played
        # Edge failed part-way (or before a word): say the rest with the
        # Windows voice rather than leave the reply unfinished or unheard —
        # unless the user cut it off, in which case nothing more is wanted.
        if not played or self._cancel.is_set() or self.fallback is None:
            return False
        log.info("Edge TTS failed — speaking the rest with %s", self.fallback.name)
        return self.fallback.speak(" ".join(unspoken), language)

    def stop(self) -> None:
        self._cancel.set()
        self.player.stop()
        if self.fallback is not None:
            self.fallback.stop()

    def close(self) -> None:
        self.stop()
        self.player.close()


async def list_voices(language_prefix: str = "") -> list[dict]:
    """Available Edge voices, optionally filtered by locale prefix (e.g. 'hi')."""
    import edge_tts

    voices = await edge_tts.list_voices()
    if language_prefix:
        voices = [v for v in voices if v["Locale"].lower().startswith(language_prefix.lower())]
    return sorted(voices, key=lambda v: (v["Locale"], v["ShortName"]))
