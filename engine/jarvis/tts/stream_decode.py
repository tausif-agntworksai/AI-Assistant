"""Edge's MP3, decoded as it arrives — so the first word plays before the last is made.

Edge streams its audio in frames over a websocket, but the speaker used to
collect the whole clip before decoding any of it: a reply's first sound waited
for every syllable of its first sentence to be synthesised. Decoding each
frame as it lands lets playback start on the first ones.

Edge also pads every clip with silence — measured at a second of it after
"Mm-hmm?" — which `trim_silence` cuts from a whole clip. A stream can't see its
own end in advance, so `SilenceGate` drops the leading silence at once and
holds back any quiet stretch until more sound arrives to prove it was a pause
rather than the padding at the end.
"""

from __future__ import annotations

import numpy as np

#: Edge's output format: audio-24khz-48kbitrate-mono-mp3.
EDGE_RATE = 24000

_EMPTY = np.zeros(0, dtype=np.float32)


def _join(chunks: list[np.ndarray]) -> np.ndarray:
    chunks = [c for c in chunks if c.size]
    if not chunks:
        return _EMPTY
    return np.concatenate(chunks).astype(np.float32, copy=False)


class Mp3Decoder:
    """Feed MP3 bytes in any chunking; get mono float32 PCM back as it decodes."""

    def __init__(self, rate: int = EDGE_RATE) -> None:
        import av

        self.rate = rate
        self._codec = av.CodecContext.create("mp3", "r")
        self._resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)

    def _pcm(self, frames) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for frame in frames:
            for resampled in self._resampler.resample(frame):
                out.append(resampled.to_ndarray().ravel())
        return out

    def _decode(self, packet) -> list[np.ndarray]:
        """One packet's audio. A packet that isn't audio — an ID3 or Xing header
        the parser passes through — is skipped rather than ending the reply."""
        import av

        try:
            return self._pcm(self._codec.decode(packet))
        except av.error.InvalidDataError:
            return []

    def feed(self, data: bytes) -> np.ndarray:
        out: list[np.ndarray] = []
        for packet in self._codec.parse(data):
            out += self._decode(packet)
        return _join(out)

    def finish(self) -> np.ndarray:
        """Whatever the parser, decoder and resampler are still holding."""
        out: list[np.ndarray] = []
        try:
            for packet in self._codec.parse(None):
                out += self._decode(packet)
        except Exception:  # noqa: BLE001 - nothing buffered is not an error
            pass
        try:
            out += self._pcm(self._codec.decode(None))
        except Exception:  # noqa: BLE001
            pass
        for resampled in self._resampler.resample(None):
            out.append(resampled.to_ndarray().ravel())
        return _join(out)


class SilenceGate:
    """Leading silence dropped; trailing silence held until it proves to be a pause.

    The threshold is absolute because a stream can't know its own peak in
    advance; `trim_silence` uses 2% of the peak, and Edge's speech peaks around
    0.5, so 0.01 sits in the same place. `pad_ms` of silence is kept either
    side, as `trim_silence` keeps, so words aren't clipped.
    """

    def __init__(self, rate: int = EDGE_RATE, threshold: float = 0.01,
                 pad_ms: int = 30) -> None:
        self.threshold = threshold
        self.pad = int(rate * pad_ms / 1000)
        self._started = False
        self._lead: list[np.ndarray] = []
        self._held: list[np.ndarray] = []

    def push(self, audio: np.ndarray) -> np.ndarray:
        """The audio that is certainly part of the speech, ready to play."""
        if not audio.size:
            return _EMPTY
        if not self._started:
            loud = np.flatnonzero(np.abs(audio) > self.threshold)
            if not loud.size:
                # Keep a little of the lead-in, for the pad before the first word.
                self._lead = [_join(self._lead + [audio])[-self.pad:]] if self.pad else []
                return _EMPTY
            self._started = True
            audio = _join(self._lead + [audio])
            loud = np.flatnonzero(np.abs(audio) > self.threshold)
            audio = audio[max(0, int(loud[0]) - self.pad):]
            self._lead = []

        loud = np.flatnonzero(np.abs(audio) > self.threshold)
        if not loud.size:
            self._held.append(audio)
            return _EMPTY
        cut = int(loud[-1]) + 1
        ready = _join(self._held + [audio[:cut]])
        self._held = [audio[cut:]] if cut < audio.size else []
        return ready

    def finish(self) -> np.ndarray:
        """The stream ended: of the trailing silence, only the pad is kept."""
        tail = _join(self._held)
        self._held = []
        return tail[: self.pad] if self._started else _EMPTY
