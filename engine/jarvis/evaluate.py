"""Measure hearing and routing — on recordings of your voice, and on real use.

Two documents argued about where a voice turn's time goes until this machine's
own log was read: speech recognition ran twice on 92% of utterances and cost
more than everything else in the turn combined, while the stage both documents
targeted first (endpointing) was the smallest. This module makes that kind of
measurement repeatable, so a change to hearing is judged by numbers, not taste.

  --eval-phrases FILE   every skill's example phrasings, with the skill the
                        rules route them to — the script to read aloud
  --record-eval DIR     say each phrase once; the real segmenter records it
  --eval DIR            replay the recordings through endpointing, recognition
                        and routing under a chosen policy, and score them
  --log-stats [FILE]    the same per-stage numbers, from the engine log of
                        real use (counts and timings only — never transcripts)

The question every number answers is whether the right skill ran — not word
error rate. "chrome kolo" is a perfect transcript of a command that worked.
"""

from __future__ import annotations

import csv
import logging
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import paths

log = logging.getLogger(__name__)

RATE = 16000
LABELS = "labels.tsv"
DEFAULT_DIR = paths.DATA_DIR / "eval"

#: How recognition decides on its second pass, for `--eval --stt-policy`.
#:   today       — the fast pass, re-decoded whenever confidence is low
#:   route-gated — the shipped default: closed commands keep the fast pass
#:   greedy      — route-gated, with a greedy (beam 1) second pass
#:   small-only  — one pass with the accurate model, no tiers at all
STT_POLICIES = ("today", "route-gated", "greedy", "small-only")
TURN_DETECTORS = ("none", "smart_turn")


# --- the phrases ------------------------------------------------------------


def phrases() -> list[tuple[str, str]]:
    """Every skill's example phrasings, with the skill the rules route them to.

    "" means no rule claims the phrase — it goes to the language model. Built
    from the registry rather than kept by hand, so a new skill's examples join
    the evaluation the moment they are written.
    """
    from .nlu.rules import route
    from .skills import load_all, registry

    load_all()
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for spec in sorted(registry.all(), key=lambda s: s.name):
        if spec.name.startswith("_"):
            continue  # test-only skills
        for example in spec.examples:
            text = example.strip()
            if not text or text.lower() in seen:
                continue
            seen.add(text.lower())
            intent = route(text)
            out.append((text, intent.skill if intent else ""))
    return out


def write_phrases(path: Path) -> int:
    rows = phrases()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["phrase", "expected_skill"])
        writer.writerows(rows)
    return len(rows)


def read_phrases(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    return [(r[0], r[1] if len(r) > 1 else "") for r in rows[1:] if r and r[0].strip()]


def _read_labels(directory: Path) -> list[tuple[str, str, str]]:
    """(file, expected skill, phrase) for every recording in `directory`."""
    path = directory / LABELS
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    return [(r[0], r[1], r[2]) for r in rows[1:] if len(r) >= 3]


# --- recording --------------------------------------------------------------


def _first_speech(audio: np.ndarray, vad: Any, threshold: float) -> int | None:
    """Sample index of the first frame the detector scores as speech."""
    vad.reset()
    size = vad.frame_size
    for start in range(0, audio.shape[0] - size + 1, size):
        if vad.probability(audio[start:start + size]) >= threshold:
            return start
    return None


def record(directory: Path, phrase_file: Path | None = None,
           limit: int | None = None) -> int:
    """Say each phrase once; keep what the live segmenter heard, labelled.

    Recorded through the same capture, detector and endpointing the assistant
    uses, so a clip ends where a real turn would have ended. Leading silence is
    trimmed to the live pre-roll. Resumable: run it again to continue.
    """
    from .audio.capture import AudioCapture, FrameAccumulator
    from .audio.decode import write_wav
    from .audio.vad import SegmentResult, create_vad, segmenter_from_config
    from .config import settings

    rows = read_phrases(phrase_file) if phrase_file else phrases()
    if limit:
        rows = rows[:limit]
    directory.mkdir(parents=True, exist_ok=True)
    done = _read_labels(directory)
    labels = directory / LABELS
    if not labels.exists():
        labels.write_text("file\texpected_skill\tphrase\n", encoding="utf-8")

    vad = create_vad(settings.vad.backend)
    capture = AudioCapture(device=settings.audio.input_device, sample_rate=RATE,
                           block_size=settings.audio.block_size)
    preroll = int(RATE * settings.vad.preroll_ms / 1000)
    saved = 0
    print(f"\n{len(rows) - len(done)} phrases to go. Say each one the way you"
          " normally would, then pause. Ctrl+C stops; run again to resume.\n")
    capture.start()
    try:
        for index in range(len(done), len(rows)):
            phrase, expected = rows[index]
            print(f"[{index + 1}/{len(rows)}]  say:  {phrase}")
            capture.drain()
            vad.reset()
            segmenter = segmenter_from_config(vad, settings.vad, RATE,
                                              no_speech_timeout_sec=8.0)
            segmenter.reset()
            frames = FrameAccumulator(vad.frame_size)
            result = None
            for block in capture.blocks():
                for frame in frames.push(block):
                    result = segmenter.push(frame)
                    if result not in (SegmentResult.WAITING, SegmentResult.SPEAKING):
                        break
                if result not in (None, SegmentResult.WAITING, SegmentResult.SPEAKING):
                    break
            if result not in (SegmentResult.COMPLETE, SegmentResult.TIMEOUT):
                print("          didn't hear that — skipping it\n")
                continue
            audio = segmenter.audio
            onset = _first_speech(audio, vad, settings.vad.threshold)
            if onset is not None:
                audio = audio[max(0, onset - preroll):]
            name = f"{index + 1:03d}.wav"
            write_wav(directory / name, audio, RATE)
            with labels.open("a", encoding="utf-8", newline="") as handle:
                csv.writer(handle, delimiter="\t").writerow([name, expected, phrase])
            saved += 1
            print(f"          saved {name} ({audio.shape[0] / RATE:.1f} s)\n")
    except KeyboardInterrupt:
        print("\nStopped. Everything recorded so far is kept.")
    finally:
        capture.stop()
    return saved


# --- evaluating -------------------------------------------------------------


@dataclass
class ClipResult:
    name: str
    phrase: str
    expected: str
    heard: str = ""
    routed: str = ""
    stt_ms: float = 0.0
    endpoint_ms: float = 0.0
    ended_by: str = ""
    cut_off: bool = False
    fast_only: bool = False

    @property
    def ok(self) -> bool:
        return self.routed == self.expected

    @property
    def wrong_skill(self) -> bool:
        """A different skill ran — the one outcome worse than not hearing."""
        return bool(self.routed) and bool(self.expected) and self.routed != self.expected


@dataclass
class Report:
    policy: str
    detector: str
    clips: list[ClipResult] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        n = len(self.clips)
        if not n:
            return {"clips": 0}
        stt = sorted(c.stt_ms for c in self.clips)
        ended = [c.endpoint_ms for c in self.clips if c.ended_by]
        return {
            "clips": n,
            "route_success_pct": round(100 * sum(c.ok for c in self.clips) / n, 1),
            "wrong_skill_pct": round(100 * sum(c.wrong_skill for c in self.clips) / n, 1),
            "unrouted_pct": round(100 * sum(bool(c.expected) and not c.routed
                                            for c in self.clips) / n, 1),
            "stt_ms_mean": round(statistics.fmean(stt)),
            "stt_ms_p95": round(stt[min(n - 1, int(0.95 * n))]),
            "endpoint_ms_mean": round(statistics.fmean(ended)) if ended else None,
            "cut_offs": sum(c.cut_off for c in self.clips),
            "fast_pass_only_pct": round(100 * sum(c.fast_only for c in self.clips) / n, 1),
        }


def _transcriber_for(policy: str, stt_cfg: Any) -> Any:
    from .stt import create_transcriber

    if policy == "small-only":
        stt_cfg = stt_cfg.model_copy(update={"model": "small", "accurate_model": ""})
    elif policy == "greedy":
        stt_cfg = stt_cfg.model_copy(update={"accurate_beam_size": 1,
                                             "accurate_best_of": 1})
    return create_transcriber(stt_cfg)


def _transcribe(transcriber: Any, policy: str, audio: np.ndarray) -> tuple[Any, bool]:
    """Recognise one clip the way `policy` would. Returns (transcript, fast-only)."""
    from .nlu.rules import route
    from .stt.policy import fast_pass_is_enough

    second = getattr(transcriber, "second_pass", None)
    if policy in ("today", "small-only") or not callable(second):
        return transcriber.transcribe(audio, RATE), False
    first = transcriber.transcribe(audio, RATE, escalate=False)
    if first.text.strip() and fast_pass_is_enough(route(first.text)):
        return first, True
    return second(audio, first, RATE), False


def _replay_endpointing(audio: np.ndarray, vad: Any, vad_cfg: Any,
                        detector: Any) -> tuple[np.ndarray, Any, bool]:
    """Push a clip through the live segmenter, frame by frame.

    Two seconds of silence are appended so every policy can reach its own end
    of turn; then anything the clip still held *after* that end is a cut-off.
    """
    from .audio.capture import FrameAccumulator
    from .audio.vad import SegmentResult, segmenter_from_config

    vad.reset()
    segmenter = segmenter_from_config(vad, vad_cfg, RATE, turn_detector=detector)
    segmenter.reset()
    stream = np.concatenate((audio, np.zeros(2 * RATE, dtype=np.float32)))
    result = None
    for frame in FrameAccumulator(vad.frame_size).push(stream):
        result = segmenter.push(frame)
        if result not in (SegmentResult.WAITING, SegmentResult.SPEAKING):
            break
    if result not in (SegmentResult.COMPLETE, SegmentResult.TIMEOUT):
        return np.zeros(0, dtype=np.float32), segmenter, False

    segment = segmenter.audio
    rest = audio[segment.shape[0]:]
    cut_off = rest.size >= vad.frame_size and \
        _first_speech(rest, vad, vad_cfg.threshold) is not None
    return segment, segmenter, cut_off


def evaluate(directory: Path, policy: str = "route-gated",
             detector_name: str = "none") -> Report:
    """Score every labelled recording in `directory` under one policy."""
    from .audio.decode import decode_audio
    from .audio.turn import create_turn_detector
    from .audio.vad import create_vad
    from .config import settings
    from .nlu.rules import route
    from .skills import load_all

    load_all()
    rows = _read_labels(directory)
    report = Report(policy=policy, detector=detector_name)
    if not rows:
        return report

    transcriber = _transcriber_for(policy, settings.stt)
    transcriber.warmup()  # model loading is not what's being measured
    accurate = getattr(getattr(transcriber, "local", None), "accurate", None)
    if accurate is not None:
        accurate.warmup()
    vad = create_vad(settings.vad.backend)
    detector = create_turn_detector(detector_name, threads=settings.stt.cpu_threads)
    if detector_name != "none" and detector is None:
        raise RuntimeError(f"turn detector {detector_name!r} could not be loaded")

    for name, expected, phrase in rows:
        audio, _ = decode_audio(str(directory / name), target_rate=RATE)
        segment, segmenter, cut_off = _replay_endpointing(audio, vad, settings.vad, detector)
        clip = ClipResult(name=name, phrase=phrase, expected=expected, cut_off=cut_off,
                          ended_by=segmenter.ended_by,
                          endpoint_ms=segmenter.endpoint_ms if segmenter.ended_by else 0.0)
        if segment.size:
            started = time.perf_counter()
            transcript, clip.fast_only = _transcribe(transcriber, policy, segment)
            clip.stt_ms = (time.perf_counter() - started) * 1000
            clip.heard = transcript.text
            intent = route(transcript.text) if transcript.text.strip() else None
            clip.routed = intent.skill if intent else ""
        report.clips.append(clip)
    return report


def print_report(report: Report, show_misses: bool = True) -> None:
    summary = report.summary()
    print(f"\nPolicy {report.policy!r}, turn detector {report.detector!r} — "
          f"{summary.get('clips', 0)} clips")
    for key, value in summary.items():
        if key != "clips":
            print(f"  {key:<22} {value}")
    if show_misses:
        misses = [c for c in report.clips if not c.ok]
        if misses:
            print("\n  Misses (said → heard → ran):")
            for clip in misses:
                print(f"    {clip.name}  {clip.phrase!r} → {clip.heard!r} → "
                      f"{clip.routed or '(model)'}"
                      f"{'  [cut off]' if clip.cut_off else ''}")


# --- the log of real use ----------------------------------------------------

_TURN = re.compile(r" turn ([0-9.]+)s ")
_STAGE = re.compile(r"\b(wake|record|stt|route|brain|act|tts) ([0-9.]+)\b")
_FACT = re.compile(r"\b(via|endpoint_by|fast_only|endpoint_ms)=(\S+)")
_STT = re.compile(r"STT ([0-9.]+)s audio -> ([0-9.]+)s compute \| \[\S+ [0-9.]+ conf ([0-9.]+)\]")
_CONFIRMED = re.compile(r"Confirmation heard .* -> (yes|no)\s*$")


def default_logs() -> list[Path]:
    """The engine's own log, and the desktop app's capture of its output."""
    import os

    candidates = [paths.ENGINE_LOG, paths.ENGINE_LOG.with_suffix(".log.1")]
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(Path(appdata) / "Jarvis" / "logs" / "engine.log")
    return [p for p in candidates if p.exists()]


def _unique_lines(files: Iterable[Path]) -> list[str]:
    """Both logs carry the same lines; keep each once, in first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for path in files:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line not in seen:
                seen.add(line)
                out.append(line)
    return out


def _quantiles(values: list[float]) -> str:
    if not values:
        return "—"
    ordered = sorted(values)
    median = ordered[len(ordered) // 2]
    p90 = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
    return f"median {median:5.2f}s  p90 {p90:5.2f}s  (n={len(ordered)})"


def log_stats(files: Iterable[Path]) -> dict[str, Any]:
    """Where real turns spent their time, and how often the slow pass ran.

    Reads timings, counts and confidences only. Transcripts in the log are
    never printed or returned.
    """
    lines = _unique_lines(files)
    stages: dict[str, list[float]] = {}
    facts: dict[str, Counter] = {"via": Counter(), "endpoint_by": Counter(),
                                 "fast_only": Counter()}
    totals: list[float] = []
    for line in lines:
        turn = _TURN.search(line)
        if not turn:
            continue
        totals.append(float(turn.group(1)))
        for stage, seconds in _STAGE.findall(line):
            stages.setdefault(stage, []).append(float(seconds))
        for key, value in _FACT.findall(line):
            if key in facts:
                facts[key][value] += 1

    # Consecutive decodes of the same audio length are the two passes of one
    # utterance; a lone decode is an utterance the fast pass settled.
    decodes = [(float(m.group(1)), float(m.group(2)), float(m.group(3)))
               for m in (_STT.search(line) for line in lines) if m]
    pairs, singles, i = [], 0, 0
    while i < len(decodes):
        if i + 1 < len(decodes) and abs(decodes[i][0] - decodes[i + 1][0]) < 1e-6:
            pairs.append((decodes[i], decodes[i + 1]))
            i += 2
        else:
            singles += 1
            i += 1
    utterances = len(pairs) + singles
    answers = Counter(m.group(1) for m in (_CONFIRMED.search(line) for line in lines) if m)

    return {
        "turns": len(totals),
        "turn_total": _quantiles(totals),
        "stages": {stage: _quantiles(values) for stage, values in sorted(stages.items())},
        "paths": dict(facts["via"]),
        "endpoint_by": dict(facts["endpoint_by"]),
        "fast_pass_accepted": dict(facts["fast_only"]),
        "utterances_decoded": utterances,
        "decoded_twice_pct": round(100 * len(pairs) / utterances, 1) if utterances else 0,
        "fast_confidence_mean": round(statistics.fmean(p[0][2] for p in pairs), 2) if pairs else None,
        "accurate_confidence_mean": round(statistics.fmean(p[1][2] for p in pairs), 2) if pairs else None,
        "second_pass_seconds_total": round(sum(p[1][1] for p in pairs)),
        "confirmations": dict(answers),
    }


def print_log_stats(stats: dict[str, Any], files: list[Path]) -> None:
    print("\nFrom " + ", ".join(str(f) for f in files))
    print(f"  turns                  {stats['turns']}   total {stats['turn_total']}")
    for stage, line in stats["stages"].items():
        print(f"    {stage:<8} {line}")
    for key in ("paths", "endpoint_by", "fast_pass_accepted", "confirmations"):
        if stats[key]:
            print(f"  {key:<22} {stats[key]}")
    print(f"  utterances decoded     {stats['utterances_decoded']}, "
          f"decoded twice {stats['decoded_twice_pct']}%")
    if stats["fast_confidence_mean"] is not None:
        print(f"  mean confidence        fast {stats['fast_confidence_mean']}, "
              f"accurate {stats['accurate_confidence_mean']}")
        print(f"  second-pass compute    {stats['second_pass_seconds_total']} s in total")
