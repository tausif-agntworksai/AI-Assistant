"""Has the speaker finished? A semantic end-of-turn check (Smart Turn v3.2).

Silence alone is a poor judge of whether a command is over. "chrome… kholo"
pauses after the noun, so a short silence window cuts it in half; a long one
makes every finished command wait out the same silence for nothing. The
segmenter splits the difference today (650 ms, or 1.3 s while little speech has
happened), and every turn pays it.

Smart Turn listens to *how* the speech ended — intonation, a trailing verb —
and answers "complete" or "still talking" from the last 8 seconds of audio. It
is consulted once a pause reaches ~200 ms: if it says complete, the turn ends
there; if not, nothing changes and the silence window still applies. So a turn
can end sooner than today, never later.

Model: pipecat-ai/smart-turn-v3, `smart-turn-v3.2-cpu.onnx` (8.7 MB int8,
BSD-2-Clause), run directly through onnxruntime. Preprocessing matches the
project's own `inference.py`: keep the last 8 s, zero-pad at the *start*,
normalise the padded window to zero mean and unit variance, then the 80-bin
Whisper log-mel over 8 s — computed here with faster-whisper's numpy extractor
rather than pulling in `transformers` for it.

The published Hindi accuracy comes from synthetic test clips, so this ships off
(`vad.turn_detector: none`) until `--eval` on real recordings says otherwise.
A check here with synthesised speech showed why: finished English questions
scored 0.94-0.97, but so did unfinished ones ("Can you please open the" 0.77),
because a synthesiser reads any fragment with a sentence-final fall; and the
commonest command shape, "क्रोम खोलो", scored only 0.23 while "सना को मैसेज भेजो
कि…" — a message about to be dictated — scored 0.81 and would have been cut off.
Only recordings of real speech can settle whether it helps.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import numpy as np

from .. import paths

log = logging.getLogger(__name__)

MODEL_FILE = "smart-turn-v3.2-cpu.onnx"
MODEL_URL = f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/{MODEL_FILE}"
RATE = 16000
WINDOW_SEC = 8
WINDOW = RATE * WINDOW_SEC

#: Anything smaller than this on disk is a failed or truncated download.
_MIN_MODEL_BYTES = 5_000_000


class TurnDetector(Protocol):
    """Scores how likely it is that the speaker has finished their turn."""

    def probability(self, audio: np.ndarray) -> float:
        """0..1 that the turn in `audio` (16 kHz mono) is complete."""


def prepare(audio: np.ndarray) -> np.ndarray:
    """The model's input window: the last 8 s, zero-padded at the start, normalised.

    Padding goes at the start because the end of the clip is what the model
    judges — the end has to stay where the end of the window is.
    """
    x = np.asarray(audio, dtype=np.float32).ravel()[-WINDOW:]
    if x.size < WINDOW:
        x = np.concatenate((np.zeros(WINDOW - x.size, dtype=np.float32), x))
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


class SmartTurn:
    """Smart Turn v3.2 on onnxruntime, CPU."""

    def __init__(self, model_path: Path, threads: int = 4) -> None:
        import onnxruntime as ort
        from faster_whisper.feature_extractor import FeatureExtractor

        options = ort.SessionOptions()
        # Measured on the development laptop, warm: 138 ms on one thread, 96 ms
        # on two, 59 ms on four (features included). The check runs while the
        # user is still being listened to, when Whisper is idle, so it can
        # borrow Whisper's threads without contending with anything.
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self._features = FeatureExtractor(feature_size=80, sampling_rate=RATE,
                                          chunk_length=WINDOW_SEC)

    def features(self, audio: np.ndarray) -> np.ndarray:
        """Whisper log-mel for the window, shaped (1, 80, 800).

        `padding=0` because the window is already exactly 8 s; faster-whisper's
        default pads 160 more samples and produces 801 frames.
        """
        mel = self._features(prepare(audio), padding=0)
        return np.asarray(mel, dtype=np.float32)[np.newaxis, :, :]

    def probability(self, audio: np.ndarray) -> float:
        outputs = self._session.run(None, {self._input: self.features(audio)})
        # The model ends in a sigmoid; the first output is the probability.
        return float(np.asarray(outputs[0]).ravel()[0])


def ensure_model() -> Path:
    """Return the local model path, downloading it once if needed."""
    paths.ensure_dirs()
    dest = paths.MODELS_DIR / MODEL_FILE
    if dest.exists() and dest.stat().st_size > _MIN_MODEL_BYTES:
        return dest

    import requests

    log.info("Downloading the Smart Turn model (~9 MB)...")
    resp = requests.get(MODEL_URL, timeout=120)
    resp.raise_for_status()
    tmp = dest.with_suffix(".onnx.part")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)  # atomic, so an interrupted download can't leave a corrupt model
    log.info("Smart Turn model saved to %s", dest)
    return dest


def model_status() -> str:
    """For `--doctor`: whether the model is on disk yet."""
    dest = paths.MODELS_DIR / MODEL_FILE
    if dest.exists() and dest.stat().st_size > _MIN_MODEL_BYTES:
        return "cached"
    return "will download (~9 MB) on first use"


def create_turn_detector(name: str = "none", threads: int = 4) -> TurnDetector | None:
    """Build the configured detector, or None — which means "silence decides".

    Any failure (no network for the download, a model that won't load) degrades
    to today's behaviour rather than costing the assistant its hearing.
    """
    if name != "smart_turn":
        return None
    try:
        detector = SmartTurn(ensure_model(), threads=threads)
    except Exception as exc:  # noqa: BLE001
        log.warning("Smart Turn unavailable (%s) — the silence window decides", exc)
        return None
    log.info("End of turn: Smart Turn v3.2, with the silence window as the fallback")
    return detector
