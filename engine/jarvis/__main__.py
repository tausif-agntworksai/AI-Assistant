"""CLI entrypoint.

Subsystems are imported lazily inside each command so that a missing optional
dependency only breaks the command that needs it — `--doctor` in particular
must keep working precisely when the environment is broken.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__, paths
from .logging_setup import setup_logging

log = logging.getLogger("jarvis.cli")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m jarvis",
        description="JARVIS — bilingual (Hindi/English) voice assistant for Windows",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python -m jarvis                          start the assistant (voice + HUD API)
  python -m jarvis --text "chrome kholo"    run one command, no microphone
  python -m jarvis --text "shutdown" --dry-run    show what it would do
  python -m jarvis --doctor                 check the environment
  python -m jarvis --test-tts "namaste"     verify the Hindi voice
""",
    )
    p.add_argument("--version", action="version", version=f"jarvis {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    p.add_argument("--quiet", action="store_true", help="log to file only")

    run = p.add_argument_group("running")
    run.add_argument("--no-audio", action="store_true",
                     help="skip the microphone; HUD and --text still work")
    run.add_argument("--no-server", action="store_true",
                     help="skip the HUD API server")

    one = p.add_argument_group("one-shot")
    one.add_argument("--text", metavar="COMMAND",
                     help="run one typed command through the full pipeline and exit")
    one.add_argument("--dry-run", action="store_true",
                     help="with --text: resolve the action but don't perform it")

    diag = p.add_argument_group("diagnostics")
    diag.add_argument("--doctor", action="store_true",
                      help="check the environment and report what is and isn't ready")
    diag.add_argument("--list-devices", action="store_true",
                      help="list audio input/output devices with their indices")
    diag.add_argument("--list-skills", action="store_true",
                      help="list every skill, grouped by category")
    diag.add_argument("--list-voices", metavar="LANG", nargs="?", const="",
                      help="list Edge TTS voices, optionally filtered (e.g. hi)")
    diag.add_argument("--test-tts", metavar="TEXT",
                      help="speak some text and exit")
    diag.add_argument("--test-stt", metavar="AUDIO_FILE",
                      help="transcribe an audio file and print the result")
    diag.add_argument("--test-mic", metavar="SECONDS", nargs="?", const="5", type=str,
                      help="record from the microphone and transcribe it")
    diag.add_argument("--tune-wake-word", metavar="TIMES", nargs="?", const="5",
                      type=str,
                      help="measure the wake word on your voice and recommend a "
                           "threshold (say it TIMES times, default 5)")
    book = p.add_argument_group("contacts")
    book.add_argument("--import-contacts", metavar="FILE",
                      help="import a .csv or .vcf address book export "
                           "(Google Contacts, Outlook, WhatsApp, iPhone)")
    book.add_argument("--import-windows-contacts", action="store_true",
                      help="import the Windows address book (~/Contacts) — "
                           "no export and no sign-in needed")
    book.add_argument("--authorise-gmail", action="store_true",
                      help="one-time Gmail consent, so email can be sent "
                           "without opening a browser each time")
    book.add_argument("--forget-gmail", action="store_true",
                      help="forget the Gmail token; email goes back to opening "
                           "a compose window")
    book.add_argument("--list-contacts", action="store_true",
                      help="show what the assistant can address you to")

    diag.add_argument("--apply", action="store_true",
                      help="with --tune-wake-word, write the recommendation to "
                           "config.yaml instead of only printing it")

    ev = p.add_argument_group(
        "evaluation",
        "Judge a change to hearing by whether the right skill ran, on your own "
        "voice and on the log of real use.")
    ev.add_argument("--eval-phrases", metavar="FILE", nargs="?", const="",
                    help="write every skill's example phrases, with the skill "
                         "each should reach (default: <data>/eval/phrases.tsv)")
    ev.add_argument("--record-eval", metavar="DIR", nargs="?", const="",
                    help="say each phrase once and keep what the live segmenter "
                         "heard (default: <data>/eval); resumable")
    ev.add_argument("--phrases", metavar="FILE",
                    help="with --record-eval: read the phrases from this file")
    ev.add_argument("--limit", metavar="N", type=int,
                    help="with --record-eval: stop after N phrases")
    ev.add_argument("--eval", metavar="DIR", nargs="?", const="", dest="eval_dir",
                    help="replay recordings through endpointing, recognition and "
                         "routing, and score them (default: <data>/eval)")
    ev.add_argument("--stt-policy", default="route-gated",
                    choices=("today", "route-gated", "greedy", "small-only"),
                    help="with --eval: how the second recognition pass is decided")
    ev.add_argument("--turn-detector", default="none", choices=("none", "smart_turn"),
                    help="with --eval: the end-of-turn check to replay")
    ev.add_argument("--compare", action="store_true",
                    help="with --eval: run every recognition policy and compare")
    ev.add_argument("--log-stats", metavar="FILE", nargs="*",
                    help="per-stage timings and second-pass rates from the engine "
                         "log of real use (default: the engine's own logs)")

    return p


# --- diagnostics -----------------------------------------------------------


def cmd_list_devices() -> int:
    try:
        import sounddevice as sd
    except Exception as exc:  # noqa: BLE001
        print(f"sounddevice unavailable: {exc}")
        print("Install dependencies first:  pip install -r requirements.txt")
        return 1

    default_in, default_out = sd.default.device
    print(f"{'idx':>4}  {'in':>3} {'out':>3}  {'rate':>6}  name")
    print("-" * 70)
    for idx, dev in enumerate(sd.query_devices()):
        marks = []
        if idx == default_in:
            marks.append("DEFAULT-IN")
        if idx == default_out:
            marks.append("DEFAULT-OUT")
        suffix = ("  <- " + ", ".join(marks)) if marks else ""
        print(
            f"{idx:>4}  {dev['max_input_channels']:>3} {dev['max_output_channels']:>3}  "
            f"{int(dev['default_samplerate']):>6}  {dev['name']}{suffix}"
        )
    print("\nSet audio.input_device in config.yaml to an index or a name substring.")
    return 0


def cmd_list_skills() -> int:
    from .skills import load_all, registry

    load_all()
    total = 0
    for category, specs in sorted(registry.by_category().items()):
        print(f"\n{category.upper()}")
        for spec in sorted(specs, key=lambda s: s.name):
            total += 1
            gate = {"safe": "  ", "confirm": " ?", "critical": " !"}[spec.risk.value]
            print(f" {gate} {spec.name:<22} {spec.description[:60]}")
            if spec.examples:
                print(f"      e.g. {spec.examples[0]!r}, {spec.examples[-1]!r}")
    print(f"\n{total} skills.   ? = asks to confirm   ! = always confirms\n")
    return 0


def cmd_list_voices(prefix: str) -> int:
    import asyncio

    from .tts.edge import list_voices

    try:
        voices = asyncio.run(list_voices(prefix))
    except Exception as exc:  # noqa: BLE001
        print(f"Could not fetch the voice list: {exc}")
        return 1

    for voice in voices:
        print(f"  {voice['ShortName']:<34} {voice['Gender']:<7} {voice['Locale']}")
    print(f"\n{len(voices)} voices. Set tts.voice_hi / tts.voice_en in config.yaml.")
    return 0


def cmd_test_tts(text: str) -> int:
    from .nlu.normalize import has_devanagari
    from .tts import create_speaker

    speaker = create_speaker()
    language = "hi" if has_devanagari(text) else "en"
    print(f"Speaking ({speaker.name}, {language}): {text!r}")
    ok = speaker.speak(text, language)
    speaker.close()
    print("Done." if ok else "Playback was interrupted or failed.")
    return 0 if ok else 1


def cmd_test_stt(path: str) -> int:
    from .audio.decode import decode_audio
    from .stt import create_transcriber

    try:
        audio, rate = decode_audio(path, target_rate=16000)
    except Exception as exc:  # noqa: BLE001
        print(f"Could not read {path}: {exc}")
        return 1

    print(f"Decoded {audio.shape[0] / rate:.1f}s at {rate} Hz. Transcribing...")
    transcript = create_transcriber().transcribe(audio, rate)
    print(f"\n  language : {transcript.language} ({transcript.language_probability:.2f})")
    print(f"  latency  : {transcript.latency:.2f}s")
    print(f"  text     : {transcript.text!r}\n")
    return 0


def cmd_test_mic(seconds: float) -> int:
    import numpy as np
    import sounddevice as sd

    from .audio.capture import resolve_device
    from .config import settings
    from .stt import create_transcriber

    from .audio.enhance import is_too_quiet, speech_rms

    device = resolve_device(settings.audio.input_device, "input")
    print(f"Recording {seconds:.0f}s — speak now...")
    recording = sd.rec(int(seconds * 16000), samplerate=16000, channels=1,
                       dtype="float32", device=device)
    sd.wait()
    audio = np.asarray(recording).ravel()

    level = speech_rms(audio, 16000)
    print(f"Captured {audio.shape[0] / 16000:.1f}s, peak {np.abs(audio).max():.3f}, "
          f"speech level {20 * np.log10(max(level, 1e-6)):.0f} dBFS")

    if is_too_quiet(audio, 16000):
        print("\n  That is too quiet for reliable recognition. Raise the input\n"
              "  level in Windows sound settings, move closer, or pick a\n"
              "  different microphone (see --list-devices).\n")

    transcript = create_transcriber().transcribe(audio, 16000)
    print(f"\n  language : {transcript.language} ({transcript.language_probability:.2f})")
    print(f"  certainty: {transcript.confidence:.2f}   (below 0.62 triggers a re-decode)")
    print(f"  backend  : {transcript.backend}")
    print(f"  text     : {transcript.text!r}\n")
    return 0


def cmd_tune_wake_word(times: int, apply: bool) -> int:
    """Measure the wake word against this microphone and this voice.

    Reported rather than silently applied unless asked: the threshold is a
    trade-off between repeating yourself and being woken by the television, and
    which side of it you want is not something a measurement can decide.
    """
    from .audio.capture import AudioCapture
    from .audio.wake_tune import explain, measure
    from .audio.wakeword import OpenWakeWord
    from .config import settings

    try:
        detector = OpenWakeWord(
            settings.wake_word.model, threshold=settings.wake_word.threshold,
            cooldown_sec=0.0,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Wake word unavailable: {type(exc).__name__}: {exc}")
        return 1

    capture = AudioCapture(device=settings.audio.input_device)
    print(f"\nSay \"hey jarvis\" {times} times, with a breath between each.")
    print("Say it the way you normally would — as two connected words, not")
    print("\"hey ... jarvis\". The model scores a pause between them far lower,")
    print("which is why saying it more slowly after being missed makes it worse.\n")

    last = [-1]

    def progress(stage: str, elapsed: float, score: float, counted: int) -> None:
        if stage == "quiet":
            print(f"\n  listening to the room... {elapsed:4.1f}s", end="", flush=True)
            return
        if counted != last[0]:
            last[0] = counted
            print(f"\n  heard {counted} of {times}...            ", end="", flush=True)

    try:
        capture.start()
        result = measure(detector, capture, say_times=times, on_progress=progress)
    except Exception as exc:  # noqa: BLE001
        print(f"\nCould not open the microphone: {type(exc).__name__}: {exc}")
        return 1
    finally:
        capture.stop()

    print("\n" + " " * 46)
    print("=" * 66)
    for line in explain(result, settings.wake_word.threshold):
        print(line)
    print("=" * 66)

    recommended = result.recommended
    if recommended is None:
        return 1
    if not apply:
        print(f"\n  To use it:  set wake_word.threshold to {recommended:.2f} in "
              "config.yaml,")
        print("              or re-run this with --apply\n")
        return 0

    if _write_threshold(recommended):
        print(f"\n  wake_word.threshold set to {recommended:.2f}. "
              "Restart for it to take effect.\n")
        return 0
    return 1


def _write_threshold(value: float) -> bool:
    """Update `wake_word.threshold` in config.yaml, creating it if need be.

    Edited as text rather than dumped from the parsed tree, because a round trip
    through the YAML loader would throw away every comment in the file — and the
    comments are most of what makes that file usable.
    """
    import re

    from . import paths

    path = paths.CONFIG_FILE
    try:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "# Written by --tune-wake-word.\n"
                "wake_word:\n"
                f"  threshold: {value:.2f}\n",
                encoding="utf-8",
            )
            print(f"  wrote {path}")
            return True

        text = path.read_text(encoding="utf-8")
        pattern = re.compile(r"^(\s*threshold\s*:\s*)([0-9.]+)", re.MULTILINE)
        if "wake_word:" in text and pattern.search(text):
            text = pattern.sub(lambda m: f"{m.group(1)}{value:.2f}", text, count=1)
        else:
            text = text.rstrip("\n") + f"\n\nwake_word:\nthreshold: {value:.2f}\n"
        path.write_text(text, encoding="utf-8")
        print(f"  updated {path}")
        return True
    except OSError as exc:
        print(f"  could not write {path}: {exc}")
        return False


def cmd_doctor() -> int:
    """Report readiness of every subsystem. Never raises."""
    from .config import settings

    ok, warn, fail = "  OK  ", " WARN ", " FAIL "
    problems = 0

    def line(status: str, label: str, detail: str = "") -> None:
        print(f"[{status}] {label:<26} {detail}")

    print(f"\nJARVIS {__version__} — environment check\n" + "=" * 72)

    print(f"\nPlatform {sys.platform}")
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 11):
        line(fail, "python version", "3.11+ required")
        problems += 1

    print("\nPaths")
    line(ok, "engine dir", str(paths.ENGINE_DIR))
    line(ok, "data dir", str(paths.DATA_DIR))
    line(ok if paths.CONFIG_FILE.exists() else warn, "config.yaml",
         str(paths.CONFIG_FILE) if paths.CONFIG_FILE.exists() else "using defaults")
    line(ok if paths.ENV_FILE.exists() else warn, ".env",
         "found" if paths.ENV_FILE.exists() else "copy .env.example to .env")

    # Required everywhere, then the ones that only exist on this platform.
    # Reporting `win32api` as missing-and-fatal on a Mac would make --doctor
    # impossible to pass there — and `scripts/build-engine` gates the whole
    # build on its exit code, so that would have blocked every macOS build.
    print("\nDependencies")
    required = [
        ("sounddevice", "microphone capture"),
        ("numpy", "audio buffers"),
        ("onnxruntime", "wake word + VAD inference"),
        ("openwakeword", "wake word models"),
        ("faster_whisper", "speech to text"),
        ("edge_tts", "Hindi/English neural speech"),
        ("av", "audio decoding"),
        ("rapidfuzz", "bilingual fuzzy matching"),
        ("indic_transliteration", "Devanagari handling"),
        ("anthropic", "LLM brain"),
        ("psutil", "device status"),
        ("fastapi", "HUD API"),
    ]
    if sys.platform == "win32":
        required += [
            ("win32api", "Windows control (pywin32)"),
            ("comtypes", "audio session control"),
            ("pycaw", "volume control"),
        ]
    elif sys.platform == "darwin":
        required += [("Quartz", "macOS window control (pyobjc)")]

    for module, purpose in required:
        try:
            __import__(module)
            line(ok, module, purpose)
        except Exception as exc:  # noqa: BLE001
            line(fail, module, f"{purpose} - {type(exc).__name__}: {exc}")
            problems += 1

    print("\nAudio")
    try:
        import sounddevice as sd

        from .audio.capture import resolve_device

        inputs = [d for d in sd.query_devices() if d["max_input_channels"] > 0]
        if inputs:
            idx = resolve_device(settings.audio.input_device, "input")
            chosen = sd.query_devices(idx if idx is not None else sd.default.device[0])
            line(ok, "input devices", f"{len(inputs)} found")
            line(ok, "configured mic", chosen["name"])
        else:
            line(fail, "input devices", "no microphone detected")
            problems += 1
    except Exception as exc:  # noqa: BLE001
        line(fail, "audio subsystem", str(exc))
        problems += 1

    print("\nModels")
    whisper_dir = paths.MODELS_DIR / "whisper"
    line(ok if whisper_dir.exists() else warn, "whisper",
         f"cached ({settings.stt.model})" if whisper_dir.exists()
         else f"will download {settings.stt.model} (~150 MB) on first run")
    if settings.stt.escalate and settings.stt.accurate_model:
        when = ("unless the fast pass already settled the command"
                if settings.stt.escalation == "route"
                else f"below {settings.stt.min_confidence:.2f} confidence")
        line(ok, "whisper (accurate pass)", f"{settings.stt.accurate_model}, used {when}")
    else:
        line(warn, "whisper (accurate pass)",
             "off — unclear speech won't get a second opinion")
    silero = paths.MODELS_DIR / "silero_vad.onnx"
    line(ok if silero.exists() else warn, "silero vad",
         "cached" if silero.exists() else "will download (~2 MB) on first run")
    try:
        from .audio.turn import model_status

        if settings.vad.turn_detector == "smart_turn":
            status = model_status()
            line(ok if status == "cached" else warn, "smart turn", status)
        else:
            line(ok, "smart turn", "off — the silence window decides when you've finished")
    except Exception as exc:  # noqa: BLE001
        line(warn, "smart turn", f"unavailable: {exc}")
    try:
        import openwakeword

        oww = __import__("pathlib").Path(openwakeword.__file__).parent / "resources" / "models"
        found = list(oww.glob("*.onnx")) if oww.exists() else []
        line(ok if found else warn, "wake word",
             f"{len(found)} model(s) cached" if found else "will download on first run")
    except Exception:  # noqa: BLE001
        line(warn, "wake word", "openwakeword not importable")

    print("\nSkills")
    try:
        from .skills import failed as failed_modules
        from .skills import load_all, registry

        count = load_all()
        by_risk: dict[str, int] = {}
        for spec in registry.all():
            by_risk[spec.risk.value] = by_risk.get(spec.risk.value, 0) + 1
        line(ok, "registered", f"{count} skills "
             f"({by_risk.get('safe', 0)} safe, {by_risk.get('confirm', 0)} confirm, "
             f"{by_risk.get('critical', 0)} critical)")
        # A module that failed to import takes its skills with it and nothing
        # else notices — in a frozen build that is a missing hidden import.
        for module, reason in sorted(failed_modules.items()):
            line(fail, f"skills.{module}", reason)
            problems += 1
    except Exception as exc:  # noqa: BLE001
        line(fail, "skill registry", str(exc))
        problems += 1

    print("\nPermissions")
    try:
        from .permissions import Capability, consent
        from .security import session

        snapshot = consent.snapshot()
        if not snapshot["asked"]:
            line(warn, "capability consent",
                 "not recorded yet — everything is allowed (command-line mode)")
        else:
            granted = [c for c in Capability if snapshot["granted"][c.value]]
            denied = [c for c in Capability if not snapshot["granted"][c.value]]
            line(ok, "capability consent", f"{len(granted)} of {len(Capability)} granted")
            if denied:
                line(warn, "  turned off", ", ".join(c.value for c in denied))
        line(ok if not settings.security.session_required else
             (ok if session.active else warn), "sign-in required",
             "yes" if settings.security.session_required else "no (command-line mode)")
    except Exception as exc:  # noqa: BLE001
        line(fail, "permissions", str(exc))
        problems += 1

    print("\nLanguage model")
    try:
        from . import llm

        snapshot = llm.selection.snapshot()
        source = "from .env" if snapshot["from_environment"] else "set in the app"
        line(ok if snapshot["has_key"] else warn, "api key",
             f"{source} — {snapshot['label']}, model {snapshot['model']}"
             if snapshot["has_key"]
             else "none yet. Rules still work; conversation and Q&A need a key")
        line(ok, "providers", ", ".join(sorted(llm.PROVIDERS)))
    except Exception as exc:  # noqa: BLE001
        line(fail, "provider registry", str(exc))
        problems += 1

    try:
        from .stt.selection import selection as speech

        snapshot = speech.snapshot()
        line(ok if snapshot["has_key"] else warn, "cloud speech",
             f"{snapshot['label']} — used only when the local model comes back empty"
             if snapshot["has_key"] else "off — local speech only")
    except Exception as exc:  # noqa: BLE001
        line(fail, "speech selection", str(exc))

    try:
        from . import gmail_api

        state = gmail_api.status()
        if state["authorised"]:
            line(ok, "gmail sending", "authorised — email sends without a browser")
        elif not state["libraries"]:
            line(warn, "gmail sending",
                 "Google libraries not installed — email opens a compose window")
        elif not state["client_configured"]:
            line(warn, "gmail sending",
                 f"no OAuth client at {state['client_path']} — "
                 "email opens a compose window")
        else:
            line(warn, "gmail sending",
                 "not authorised yet — run --authorise-gmail")
    except Exception as exc:  # noqa: BLE001
        line(fail, "gmail sending", str(exc))
        problems += 1

    print("\n" + "=" * 72)
    if problems:
        print(f"{problems} problem(s) found. Run:  pip install -r requirements.txt\n")
        return 1
    print("All required components present.\n")
    return 0


# --- evaluation ------------------------------------------------------------


def cmd_eval_phrases(target: str) -> int:
    from .evaluate import DEFAULT_DIR, write_phrases

    path = Path(target) if target else DEFAULT_DIR / "phrases.tsv"
    count = write_phrases(path)
    print(f"  Wrote {count} phrases to {path}")
    return 0


def cmd_record_eval(target: str, phrase_file: str | None, limit: int | None) -> int:
    from .evaluate import DEFAULT_DIR, record

    directory = Path(target) if target else DEFAULT_DIR
    try:
        saved = record(directory, Path(phrase_file) if phrase_file else None, limit)
    except Exception as exc:  # noqa: BLE001
        print(f"  Could not record: {type(exc).__name__}: {exc}")
        return 1
    print(f"  Saved {saved} recording(s) to {directory}")
    return 0


def cmd_eval(target: str, policy: str, detector: str, compare: bool) -> int:
    from .evaluate import DEFAULT_DIR, STT_POLICIES, evaluate, print_report

    directory = Path(target) if target else DEFAULT_DIR
    policies = STT_POLICIES if compare else (policy,)
    reports = []
    for name in policies:
        try:
            report = evaluate(directory, name, detector)
        except Exception as exc:  # noqa: BLE001
            print(f"  {name}: could not run — {type(exc).__name__}: {exc}")
            continue
        if not report.clips:
            print(f"  No recordings in {directory}. Make some with --record-eval.")
            return 1
        print_report(report, show_misses=not compare)
        reports.append(report)

    if compare and reports:
        print("\n  policy        route-ok  wrong  stt-mean  stt-p95  fast-only")
        for report in reports:
            s = report.summary()
            print(f"  {report.policy:<12}  {s['route_success_pct']:>6}%  "
                  f"{s['wrong_skill_pct']:>4}%  {s['stt_ms_mean']:>6}ms  "
                  f"{s['stt_ms_p95']:>5}ms  {s['fast_pass_only_pct']:>7}%")
    return 0 if reports else 1


def cmd_log_stats(files: list[str]) -> int:
    from .evaluate import default_logs, log_stats, print_log_stats

    paths_ = [Path(f) for f in files] if files else default_logs()
    paths_ = [p for p in paths_ if p.exists()]
    if not paths_:
        print("  No engine log found yet.")
        return 1
    print_log_stats(log_stats(paths_), paths_)
    return 0


# --- running ---------------------------------------------------------------


def cmd_text(text: str, dry_run: bool) -> int:
    from .orchestrator import orchestrator

    orchestrator.start(with_audio=False)
    reply = orchestrator.handle_text(text, source="text", dry_run=dry_run)
    print(f"\n  {reply}\n" if reply else "\n  (no reply)\n")
    orchestrator.stop()
    return 0


def cmd_run(no_audio: bool, no_server: bool) -> int:
    import signal

    from .orchestrator import orchestrator

    orchestrator.start(with_audio=not no_audio)

    def shutdown(*_: object) -> None:
        print()
        orchestrator.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    try:
        signal.signal(signal.SIGTERM, shutdown)
    except (AttributeError, ValueError):
        pass

    if no_server:
        print("\nListening. Press Ctrl+C to stop.\n")
        try:
            import threading

            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            orchestrator.stop()
        return 0

    from .server import serve

    try:
        serve(orchestrator)
    except KeyboardInterrupt:
        pass
    finally:
        orchestrator.stop()
    return 0


# --- contacts ---------------------------------------------------------------


def cmd_import_contacts(path: str) -> int:
    """Import an address book export. The one step that makes messaging work."""
    from . import contacts

    source = Path(path)
    if not source.exists():
        print(f"  No such file: {source}")
        return 1
    try:
        count = contacts.import_file(source)
    except OSError as exc:
        print(f"  Could not read {source.name}: {exc}")
        return 1

    if not count:
        print(f"  Read {source.name}, but found no contacts with a number or "
              "an email in it.")
        return 1
    print(f"  Imported {count} contacts from {source.name}.")
    return 0


def cmd_import_windows_contacts() -> int:
    from . import contacts

    folder = Path.home() / "Contacts"
    count = contacts.import_windows_people(folder)
    if not count:
        print(f"  Nothing to import from {folder}.")
        print("  That folder is empty on most machines unless you use the "
              "People or Mail app. Export from your phone or Google Contacts "
              "and use --import-contacts instead.")
        return 1
    print(f"  Imported {count} contacts from {folder}.")
    return 0


def cmd_authorise_gmail() -> int:
    """The one-time consent. Deliberately not reachable from a spoken turn."""
    from . import gmail_api

    state = gmail_api.status()
    if state["authorised"]:
        print("  Gmail is already authorised. Use --forget-gmail to undo it.")
        return 0

    print("  Opening your browser for Google consent (send-only access)...")
    ok_, message = gmail_api.authorise()
    print(f"  {message}")
    return 0 if ok_ else 1


def cmd_forget_gmail() -> int:
    from . import gmail_api

    if not gmail_api.token_path().exists():
        print("  Gmail was not authorised.")
        return 0
    if gmail_api.sign_out():
        print("  Gmail token removed. Email will open a compose window again.")
        return 0
    print("  Could not remove the token.")
    return 1


def cmd_list_contacts() -> int:
    from . import contacts

    rows = contacts.entries()
    if not rows:
        print("  No contacts yet. Import some with --import-contacts FILE, or "
              "say \"save Sana's number as ...\".")
        return 1
    for contact in rows:
        reach = contact.phone or contact.email
        print(f"  {contact.name:<28} {reach:<20} ({contact.source})")
    print(f"\n  {len(rows)} contacts.")

    remembered = contacts.store.load(contacts.ALIASES, {})
    if remembered:
        print("\n  Remembered:")
        for spoken, name in sorted(remembered.items()):
            print(f"    {spoken!r} -> {name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO, quiet=args.quiet)
    paths.ensure_dirs()

    if args.list_devices:
        return cmd_list_devices()
    if args.doctor:
        return cmd_doctor()
    if args.list_skills:
        return cmd_list_skills()
    if args.list_voices is not None:
        return cmd_list_voices(args.list_voices)
    if args.test_tts:
        return cmd_test_tts(args.test_tts)
    if args.test_stt:
        return cmd_test_stt(args.test_stt)
    if args.test_mic:
        return cmd_test_mic(float(args.test_mic))
    if args.tune_wake_word:
        return cmd_tune_wake_word(int(args.tune_wake_word), args.apply)
    if args.import_contacts:
        return cmd_import_contacts(args.import_contacts)
    if args.import_windows_contacts:
        return cmd_import_windows_contacts()
    if args.authorise_gmail:
        return cmd_authorise_gmail()
    if args.forget_gmail:
        return cmd_forget_gmail()
    if args.list_contacts:
        return cmd_list_contacts()
    if args.eval_phrases is not None:
        return cmd_eval_phrases(args.eval_phrases)
    if args.record_eval is not None:
        return cmd_record_eval(args.record_eval, args.phrases, args.limit)
    if args.eval_dir is not None:
        return cmd_eval(args.eval_dir, args.stt_policy, args.turn_detector, args.compare)
    if args.log_stats is not None:
        return cmd_log_stats(args.log_stats)
    if args.text:
        return cmd_text(args.text, args.dry_run)

    return cmd_run(args.no_audio, args.no_server)


if __name__ == "__main__":
    sys.exit(main())
