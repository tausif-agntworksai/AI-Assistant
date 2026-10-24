# Jarvis — Architecture, Workflow and Tooling

> **Repository:** `AI-Assistance` · **Product:** Jarvis · **Version:** 0.1.0 (engine and desktop)
> **Written against:** commit `c51ccb0` ("Wake-word, contacts, and messaging improvements"),
> **updated** for the improvement-roadmap work: consent before listening, working
> "stop", route-gated speech recognition, gapless and streamed speech, streamed
> model replies, on-screen confirmation, contacts import, the evaluation harness,
> long-term memory and "look at my screen".
>
> Companion documents:
> [README.md](../README.md) — what the assistant does and how to set it up ·
> [HEARING.md](HEARING.md) — wake-word and speech-recognition measurements ·
> [BUGS.md](BUGS.md) — fixed bugs and the tests that keep them fixed

This document explains how the application is put together: which processes
exist, what each module is responsible for, how a spoken sentence becomes an
action, which technologies are used where, and how the whole thing is built,
tested and shipped. Every number and name here was checked against the source;
where the source and an older document disagree, the source wins and the
difference is listed in [§12](#12-discrepancies-found-while-writing-this).

---

## Contents

1. [Overview](#1-overview)
2. [System architecture](#2-system-architecture)
3. [Technology stack](#3-technology-stack)
4. [Repository layout](#4-repository-layout)
5. [The engine (Python)](#5-the-engine-python)
6. [The desktop app (Electron + React)](#6-the-desktop-app-electron--react)
7. [The interface between the two](#7-the-interface-between-the-two)
8. [Security model](#8-security-model)
9. [End-to-end workflows](#9-end-to-end-workflows)
10. [Build, run, test, package](#10-build-run-test-package)
11. [Extending the system](#11-extending-the-system)
12. [Discrepancies found while writing this](#12-discrepancies-found-while-writing-this)

---

## 1. Overview

Jarvis is a bilingual (Hindi, English and Hinglish) voice assistant for
Windows. You say **"hey jarvis"** and then a command — *"chrome kholo"*,
*"volume pachaas kar do"*, *"explain quantum computing"* — and it opens apps,
controls volume, brightness, windows and power, runs timers, sends messages,
answers questions, and replies out loud in the language you used.

Three principles shape the whole architecture:

| Principle | What it means in the code |
|---|---|
| **Local-first** | Wake word, voice-activity detection, speech recognition and the common-command router all run on the machine. Audio is not transcribed, stored or sent until the wake word fires. The language model is asked only when the offline rules don't recognise a phrasing, or for the conversational skills. |
| **The engine enforces, the UI displays** | Every decision — routing, permissions, risk gating, auditing — happens in the Python engine. The Electron app supervises the engine and renders its state; it holds no assistant logic and can reconnect at any time. |
| **Sign-in gates the microphone** | When launched from the desktop app, the engine starts with its microphone closed and opens it only after the app reports a verified, signed-in user. The sign-in screen decides whether the machine is listening at all. |

---

## 2. System architecture

### 2.1 Two processes

```
┌──────────────────────── Desktop app · Electron + TypeScript ────────────────────────┐
│  Main process (Node)                         Renderer (sandboxed React pages)       │
│   · window, tray icon, Ctrl+Alt+J            · auth.html     sign-in, 2FA            │
│   · Firebase sign-in over REST    ◀─ IPC ─▶  · consent.html  permission screen       │
│   · session + API keys, encrypted            · index.html    HUD + Settings          │
│     with safeStorage (DPAPI)                          │                              │
│   · spawns and supervises the engine                  │                              │
└───────────┬───────────────────────────────────────────┼──────────────────────────────┘
            │ spawn with env:                           │ HTTP + WebSocket
            │  JARVIS_PORT, JARVIS_API_TOKEN,           │ http://127.0.0.1:<port>
            │  JARVIS_REQUIRE_SESSION=1                 │ ws://127.0.0.1:<port>/ws
            │ + authenticated HTTP calls                │ (bearer token required)
┌───────────▼───────────────────────────────────────────▼──────────────────────────────┐
│  Engine · Python  (`python -m jarvis`, or jarvis-engine.exe when packaged)           │
│                                                                                      │
│   server.py (FastAPI + uvicorn) ◀── bus.py (EventBus) ◀── orchestrator.py            │
│                                                                                      │
│   mic ▶ capture ▶ wake word ▶ VAD ▶ enhance ▶ Whisper ▶ normalise ▶ rules ─┐         │
│                                                                   miss │   │ hit     │
│                                                                        ▼   ▼         │
│                                                          LLM brain ──▶ skill registry ──▶ Windows
│                                                                            │         │
│   speakers ◀ player ◀ TTS (Edge neural / SAPI) ◀ voice layer ◀ skill reply ┘         │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

The engine owns the microphone, every model, and every action on the machine.
The desktop app is the face: it signs the user in, asks for permissions, holds
API keys, starts the engine and draws its state. Because the only link between
them is a localhost API, the engine also runs perfectly well on its own from a
terminal (`python -m jarvis`), and the HUD is just one client of it.

### 2.2 External services, and who calls them

Nothing below is contacted while the assistant is idle.

| Service | Called by | When |
|---|---|---|
| Firebase Authentication (Identity Toolkit v1/v2, Secure Token API) | desktop main process | sign-up, sign-in, TOTP, token refresh (~hourly) |
| LLM provider — Anthropic, OpenAI, Gemini, Groq, DeepSeek or Mistral | engine | a command the rules missed (streamed when `brain.stream` is on), a conversational skill, "look at my screen" (one picture, after a yes), or validating a key in Settings |
| Hugging Face (`pipecat-ai/smart-turn-v3`) | engine | only if `vad.turn_detector: smart_turn` — one 8.7 MB model download |
| Microsoft Edge neural TTS (`edge-tts`) | engine | speaking a reply; rendering the wake-word cue once |
| OpenAI or Deepgram speech-to-text | engine | only if a cloud key is set **and** both local passes failed |
| wttr.in | engine | `get_weather` (no key) |
| Google News RSS | engine | `get_news` |
| Gmail API (`gmail.send` scope only) | engine | `send_message` to an email address, once authorised with `--authorise-gmail` |
| Hugging Face (via faster-whisper) · GitHub (Silero VAD file, openWakeWord `download_models`) | engine | first-run model downloads into `models/` |
| `1.1.1.1:53`, `8.8.8.8:53` | engine | TCP connectivity probe, cached 30 s online / 5 s offline |

### 2.3 Threads inside the engine

The engine mixes realtime audio threads with an asyncio web server, so knowing
which thread does what explains most of its design.

| Thread | Started by | Responsibility |
|---|---|---|
| PortAudio callback | `sounddevice` | Copies each 512-sample block into a queue — nothing else, so audio is never dropped |
| `listen` | `Orchestrator._start_audio()` | The audio loop: wake word, segmentation, then the whole turn (STT → route → skill) |
| `warmup` | `Orchestrator.start()` | Loads the fast Whisper model; the accurate model loads in the background after it |
| `speak` | `Orchestrator.speak_async()` | Synthesis and playback, so the listen loop keeps hearing (needed for barge-in) |
| `turn-timing` | `speak_async()`, `_end_streamed_turn()` | Waits for the first audible sample, then closes the turn's latency record |
| `brain-stream` | `_interpret_streamed()` | Reads a streamed model reply and feeds `StreamedReply` sentence by sentence |
| `speak-stream` | `_speak_streamed()` | Speaks a streamed reply's sentences as they are released (holds `_speak_lock` from the start) |
| `speak-end` | `_end_streamed_turn()` | Waits for a streamed reply to finish being said, then IDLE and the follow-up window |
| `tts` (pool) | `EdgeSpeaker._speak_chunks()` | Synthesises the next sentence while the current one plays |
| asyncio event loop | uvicorn | HTTP and WebSocket; blocking work goes through `asyncio.to_thread` |
| timer threads | productivity skills | Timers and alarms that announce themselves out loud |

Three locks keep turns orderly: `_busy` (one utterance handled at a time),
`_speak_lock` (one reply spoken at a time), and the cancellation token in
`cancel.control.turn()` (any thread can call the running turn off). `_busy` is
taken *before* the cancellable slot, so a turn queued behind the lock cannot
claim the slot from the one actually running. While a voice turn waits for a
streamed reply (`_await_brain`), the listen thread keeps reading the
microphone — it is still the only reader — and feeds the wake-word detector,
so barge-in works during a reply that is still being written.

`bus.publish()` is the bridge from those threads to the web server: it is
thread-safe, never blocks, and hands each event to the asyncio loop with
`call_soon_threadsafe`.

---

## 3. Technology stack

### 3.1 Engine (Python 3.11+, developed and tested on 3.14)

| Area | Technology | Used for | Where |
|---|---|---|---|
| Audio I/O | `sounddevice` (PortAudio), `numpy`, `scipy` | Capture, playback, DSP | `audio/capture.py`, `audio/player.py` |
| Audio decoding | PyAV (`av`), stdlib `wave` fallback | Edge TTS MP3 → PCM, `--test-stt` files | `audio/decode.py` |
| Wake word | **openWakeWord** (`hey_jarvis` ONNX) on **onnxruntime** | Local, always-on detection | `audio/wakeword.py` |
| Voice activity | **Silero VAD** (ONNX, run directly through onnxruntime — avoids the ~2 GB torch dependency); RMS energy fallback | End-of-utterance detection | `audio/vad.py` |
| Turn detection (optional) | **Smart Turn v3.2** (ONNX, Whisper log-mel features from faster-whisper's extractor) | Ends a turn *earlier* than the silence window when the sentence is complete; off by default | `audio/turn.py` |
| Speech-to-text | **faster-whisper** (CTranslate2, int8, CPU) — `base` fast pass, `small` accurate pass, route-gated | Transcription with auto language detection | `stt/local_whisper.py`, `stt/tiered.py`, `stt/policy.py` |
| Cloud STT (optional) | OpenAI transcription or Deepgram `nova-3`, over REST | Last-resort fallback | `stt/cloud.py`, `stt/selection.py` |
| Text-to-speech | **edge-tts** ≥ 7.3.1 (older clients get HTTP 403); Windows SAPI via `win32com` offline and as Edge's runtime fallback | Spoken replies; the first sentence's MP3 frames are decoded as they arrive (PyAV `CodecContext.parse`) | `tts/edge.py`, `tts/stream_decode.py`, `tts/sapi.py` |
| Bilingual NLU | `indic-transliteration`, `rapidfuzz`, hand-written regex rules | Devanagari → Roman, fuzzy matching, intent rules | `nlu/` |
| Language models | `anthropic` SDK (Claude, `messages.stream` for streaming); plain `requests` with server-sent events for OpenAI, Groq, DeepSeek, Mistral and Gemini | Tool-calling fallback brain, streamed replies, one-picture screen questions | `llm/`, `llm/streaming.py`, `nlu/llm.py`, `reply_stream.py` |
| Encryption at rest | DPAPI via `win32crypt` (pywin32) | Long-term memory, per account | `memory.py` |
| Window capture | `PrintWindow(PW_RENDERFULLCONTENT)` via ctypes + `win32ui`; `mss` region fallback; OpenCV JPEG | "Look at my screen", in memory only | `screen.py` |
| Local API | **FastAPI**, **uvicorn**, `websockets`, **pydantic v2** | HUD API and event stream | `server.py` |
| Configuration | `pydantic`, `PyYAML`, `python-dotenv` | Typed config with YAML and `.env` overrides | `config.py` |
| Windows control | `pywin32`, `comtypes`, `pycaw`, `WMI`, PowerShell | Windows, focus, per-app volume, brightness, Store apps, Wi-Fi | `winutil.py`, `skills/*` |
| Cross-platform control | `psutil`, `pyautogui`, `pyperclip`, `mss` | Battery/CPU, keystrokes, clipboard, screenshots | `skills/*` |
| Camera | `opencv-python-headless` | Grab one webcam frame | `skills/camera.py` |
| Gmail | `google-api-python-client`, `google-auth-oauthlib` | Send mail with `gmail.send` scope | `gmail_api.py` |
| HTTP | `requests` | Weather, news, LLM REST adapters | — |
| Tests | `pytest` | 49 test files, 1,087 tests | `engine/tests/` |
| Freezing | **PyInstaller** (one-folder mode) | Ships the engine without Python | `engine/jarvis-engine.spec` |

Windows-only wheels (`pywin32`, `comtypes`, `pycaw`, `WMI`) carry platform
markers in `requirements.txt`, and every import of them is lazy, so the
portable skills still install and run on macOS or Linux.

### 3.2 Desktop app

| Area | Technology | Used for |
|---|---|---|
| Shell | **Electron ^43** | Window, tray, global hotkey, child process, `safeStorage` |
| Language | **TypeScript ^5.7** — CommonJS for main/preload, ESNext + bundler resolution for the renderer | Type-checked both halves with separate `tsconfig`s |
| UI | **React 18** | Three screens: Auth, Consent, HUD (with Settings inside) |
| Bundler | **Vite 5** + `@vitejs/plugin-react` | Builds three HTML entry points into `renderer-dist/` with `base: "./"` for `file://` loading |
| Authentication | **Firebase Authentication** over REST (no SDK), Identity Platform **TOTP** multi-factor | Self-serve accounts with mandatory 2FA |
| Secret storage | Electron **`safeStorage`** (DPAPI on Windows) | Refresh token and API keys, encrypted at rest |
| QR codes | `qrcode` (optional dependency) | TOTP enrolment QR rendered locally as SVG |
| Installer | **electron-builder ^26** | NSIS installer, Windows x64 |
| Tooling scripts | PowerShell, Node ESM scripts | Engine freezing, shortcut creation, icon generation, shipping env file |

---

## 4. Repository layout

```
AI-Assistance/
├── README.md                    user-facing guide: features, setup, configuration
├── docs/
│   ├── ARCHITECTURE.md          this document
│   ├── BUGS.md                  fixed bugs and their regression guards
│   └── HEARING.md               wake-word / STT measurements and model choices
│
├── engine/                      ── the Python engine ──
│   ├── jarvis/
│   │   ├── __main__.py          CLI: run, --text, --doctor, diagnostics, contacts, Gmail
│   │   ├── orchestrator.py      the listening state machine; where everything meets
│   │   ├── bus.py               thread-safe event bus (engine → HUD)
│   │   ├── server.py            FastAPI HTTP + WebSocket API on loopback
│   │   ├── config.py            pydantic settings: defaults ← config.yaml ← env
│   │   ├── paths.py             data/config/log locations per OS, frozen vs source
│   │   ├── security.py          API token, session lock, rate limiter, secret redaction
│   │   ├── permissions.py       capabilities (consent), risk tiers, confirmation gate, audit log
│   │   ├── context.py           short-lived turn memory and pronoun resolution
│   │   ├── memory.py            long-term memory: facts on request, DPAPI-encrypted, per account
│   │   ├── screen.py            "look at my screen": target window, PrintWindow capture, in-memory JPEG
│   │   ├── reply_stream.py      sentence assembler + StreamedReply (model text → speech as it arrives)
│   │   ├── evaluate.py          evaluation harness: phrase lists, clip recording/replay, log stats
│   │   ├── cancel.py            per-turn cancellation token, cancel hooks, "stop" detection
│   │   ├── metrics.py           per-stage turn timing → log line + TIMING event
│   │   ├── voice.py             reply wording/register, applied after every decision
│   │   ├── net.py               cached connectivity check and offline messages
│   │   ├── announce.py          unprompted speech (timers, reminders)
│   │   ├── app_index.py         fuzzy index of installed apps (6 sources)
│   │   ├── resolve.py           shared candidate → score → decide pipeline
│   │   ├── contacts.py          address book import (CSV, vCard, Windows) + learned aliases
│   │   ├── messaging.py         messaging apps, recipient resolution, deep links
│   │   ├── gmail_api.py         optional Gmail send (OAuth, send-only scope)
│   │   ├── winutil.py           subprocess/PowerShell, windows, focus, keystrokes, elevation
│   │   ├── store.py             tiny JSON store for notes, reminders, preferences
│   │   ├── logging_setup.py     rotating UTF-8 log file + console
│   │   ├── audio/               capture, wakeword, vad, turn (Smart Turn), enhance, earcon, player, decode, wake_tune
│   │   ├── stt/                 base, local_whisper, tiered, cloud, selection, policy (route-gated escalation)
│   │   ├── tts/                 base, edge, sapi, stream_decode (incremental MP3 + silence gate)
│   │   ├── nlu/                 normalize, rules, llm (the brain), confirm
│   │   ├── llm/                 base, anthropic_provider, gemini_provider, openai_compatible, streaming
│   │   └── skills/              registry + 17 skill modules (87 skills)
│   ├── tests/                   pytest suite (49 files)
│   ├── config.example.yaml      documented defaults, copied to config.yaml on first run
│   ├── .env.example             optional keys for command-line use
│   ├── requirements.txt         dependencies, with platform markers
│   ├── setup.ps1                creates .venv, installs deps, runs --doctor
│   ├── run-engine.bat           runs the engine from .venv, passing arguments through
│   ├── run_engine.py            PyInstaller entry point
│   ├── jarvis-engine.spec       PyInstaller build spec
│   └── mic-shootout.py          microphone comparison utility
│
└── desktop/                     ── the Electron app ──
    ├── src/
    │   ├── main.ts              windows, tray, hotkey, IPC handlers, screen gate, boot
    │   ├── engine.ts            spawn/supervise engine, port pick, token, authed API calls
    │   ├── preload.ts           contextBridge: window.jarvis / auth / ai / consent / contacts
    │   ├── config.ts            Firebase config, auth enforcement, offline grace
    │   ├── consent.ts           capability manifest (18 entries) and its store
    │   ├── llmKeys.ts           per-user API keys, encrypted with safeStorage
    │   ├── log.ts               desktop.log for a GUI process with no console
    │   └── auth/
    │       ├── firebaseAuth.ts  Firebase REST: sign-up/in, verify, TOTP, refresh
    │       └── session.ts       the gate state machine, token persistence, refresh timer
    ├── renderer-src/
    │   ├── index.html, auth.html, consent.html   three entry points (each with a CSP)
    │   └── src/
    │       ├── main-hud.tsx, main-auth.tsx, main-consent.tsx
    │       ├── screens/         Hud, Auth, Consent, Settings (+ CSS)
    │       ├── components/      Orb, MicCheck, WindowControls, ui primitives
    │       ├── useEngine.ts     WebSocket, reconnect loop, event reducer, /command
    │       ├── bridge.ts        typed access to the preload APIs
    │       ├── useTheme.ts      system / light / dark
    │       └── theme.css        design tokens for both themes
    ├── scripts/                 build-engine.ps1, make-app-env.mjs, make-icon.mjs, make-shortcut.ps1
    ├── build/                   icon.ico, permissions.txt (shown by the installer)
    ├── assets/icon.png
    ├── vite.config.ts, tsconfig.json, package.json
    └── .env.example             Firebase web config + JARVIS_REQUIRE_AUTH
```

---

## 5. The engine (Python)

### 5.1 Entry points and CLI

`python -m jarvis` runs `jarvis/__main__.py:main()`. The packaged build starts
at `run_engine.py`, which calls the same `main()`. Subsystems are imported
lazily inside each command, so a missing optional dependency breaks only the
command that needs it — and `--doctor` keeps working when the environment is
broken.

| Command | What it does |
|---|---|
| *(no flags)* | Start the orchestrator (microphone + wake word) and the HUD API server |
| `--no-audio`, `--no-server` | Skip the microphone, or skip the API server |
| `--text "chrome kholo"` | Run one typed command through the full pipeline and exit |
| `--text "…" --dry-run` | Resolve the action but don't perform it |
| `--doctor` | Check Python, dependencies, audio devices, models, skills, permissions, keys, Gmail |
| `--list-skills`, `--list-devices`, `--list-voices [LANG]` | Inspect skills, audio devices, Edge voices |
| `--test-tts TEXT`, `--test-stt FILE`, `--test-mic [SECONDS]` | Exercise one stage in isolation |
| `--tune-wake-word [N] [--apply]` | Measure your voice and room, recommend (and optionally write) a threshold |
| `--import-contacts FILE`, `--import-windows-contacts`, `--list-contacts` | Manage the address book (also a button in Settings) |
| `--authorise-gmail`, `--forget-gmail` | One-time Gmail consent, or revoke it |
| `--eval-phrases [FILE]` | Write a phrase list from every skill's examples, expected intent = today's router |
| `--record-eval DIR [--phrases FILE] [--limit N]` | Prompt for each phrase and record it through the real segmenter (WAV + label, under the data folder) |
| `--eval DIR [--stt-policy today\|route-gated\|greedy\|small-only] [--turn-detector none\|smart_turn] [--compare]` | Replay recorded clips: route success, wrong-skill rate, endpoint wait, STT time per policy |
| `--log-stats [FILES]` | Per-stage latency and escalation aggregates from `engine.log` — counts only, never transcript text |

### 5.2 Configuration and files on disk

Settings are layered, each layer overriding the one before:

```
pydantic defaults (config.py)
   ← config.yaml          (engine\ from source; %LOCALAPPDATA%\Jarvis\ when installed)
   ← environment          (JARVIS_PORT, JARVIS_REQUIRE_SESSION, *_API_KEY, CLOUD_STT_*)
   ← runtime pushes       (desktop app: POST /llm, /speech, /consent, /session/*)
```

`config.yaml` and `.env` are created from their examples on first run, and an
invalid `config.yaml` logs an error and falls back to the defaults rather than
stopping the engine. The configuration sections are `audio`, `wake_word`,
`vad`, `stt`, `tts`, `brain`, `permissions`, `security`, `server`,
`assistant` and `messaging`; [config.example.yaml](../engine/config.example.yaml)
documents every key.

Environment variables the engine reads:

| Variable | Set by | Effect |
|---|---|---|
| `JARVIS_PORT` | desktop app | Port to bind (overrides `server.port`) |
| `JARVIS_API_TOKEN` | desktop app | The bearer token; otherwise one is generated and saved to `<data>/api-token` |
| `JARVIS_REQUIRE_SESSION` | desktop app (`1`) | Keep the microphone shut and refuse commands until `/session/unlock` |
| `JARVIS_DATA_DIR` | tests | Relocate all runtime data |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `MISTRAL_API_KEY` | `.env` | Command-line key for that provider (a key pushed from the app takes precedence) |
| `CLOUD_STT_PROVIDER`, `CLOUD_STT_API_KEY` | `.env` | Optional cloud speech fallback (`openai` or `deepgram`) |

Where things live at runtime (Windows):

| Path | Contents |
|---|---|
| `%LOCALAPPDATA%\Jarvis\models\` | Whisper, Silero VAD and wake-word models (~150 MB, plus ~480 MB for `small`) |
| `%LOCALAPPDATA%\Jarvis\logs\engine.log`, `audit.jsonl` | Engine log; one JSON line per attempted action (rotated at 1 MB) |
| `%LOCALAPPDATA%\Jarvis\cache\app_index.json` | Cached app index |
| `%LOCALAPPDATA%\Jarvis\store\` | Notes, reminders, timers, contacts, learned name aliases; `memory-<uid>.bin` — remembered facts, DPAPI-encrypted, one file per account |
| `%LOCALAPPDATA%\Jarvis\eval\` | Clips recorded with `--record-eval` (never in the repository) |
| `%LOCALAPPDATA%\Jarvis\consent.json`, `api-token` | Engine's copy of the consent record; command-line API token |
| Electron `userData` | `session.bin` (encrypted refresh token), `keys-<uid>.bin` (encrypted API keys), `consent.json` |
| Electron `logs` | `desktop.log` (main process), `engine.log` (engine stdout captured by the app) |
| `Pictures\Jarvis\` | Photos taken by `take_photo` |

### 5.3 The orchestrator and its state machine

[orchestrator.py](../engine/jarvis/orchestrator.py) is where every subsystem
meets. Voice, `--text` and the HUD all converge on the same `_handle()` method,
so a typed command exercises exactly the path a spoken one takes.

The engine is always in one of eight states (`bus.State`), each mirrored by the
HUD orb:

```
 STARTING ──▶ IDLE ──── wake word · Ctrl+Alt+J · HUD orb · follow-up latch ────▶ LISTENING
               ▲                                                                     │
               │                                       trailing silence (650 ms,    │
               │                                       1300 ms while speech is short)│
               │                                                                     ▼
               │◀───────────── nothing intelligible / discarded ─────────────── THINKING
               │                                                          (STT, route, LLM)
               │                                                                     │
               │                         gated skill: ask out loud, listen for yes   ▼
               │                              CONFIRMING ◀──────────────────────── ACTING
               │                                   └───────── yes / no ───────────▶ │
               │                                                                     ▼
               └──── reply finished ── opens a 6 s follow-up window ──────────── SPEAKING

 ERROR is published when something fails (microphone unavailable, engine crash).
```

Behaviours worth knowing:

- **Startup** (`start()`): load all skills → build the app index → restore
  persisted timers → create the speaker → prepare the wake-word cue in the
  background → install the voice confirmer → build the transcriber, wake word
  and VAD → warm up Whisper on a thread → open the microphone *only if*
  `_may_listen()` (microphone consent granted **and**, when required, a session
  is unlocked).
- **Barge-in**: while a reply is playing, the loop still scores frames for the
  wake word; a detection stops playback and starts listening. During a reply
  that is still being *written* (a streamed model answer), the listen thread is
  waiting in `_await_brain()` and does the same scoring there; a detection
  cancels the turn and sets `_barge_in`, so the loop starts listening without
  draining what the user has already said.
- **"Stop" stops the work, not just the sound**: `_handle()` takes `_busy`, then
  the cancellable slot, and checks the token before every skill. "stop" / "ruko"
  (or the HUD) cancels the token: a model request in flight is closed, its
  actions never run, and the turn ends quietly (`Turn.cancelled`).
- **Streamed replies** (`brain.stream`, on by default): the model's answer is
  spoken sentence by sentence while it is written — see §5.13. A tool call ends
  the model's speech (*speech yields to action*); the tools run after the
  stream closes, and anything said next queues behind what was streamed.
- **Confirmation by voice or by click**: a voice turn listens for the answer on
  the listen thread; a typed (HUD) turn never reads the microphone — its prompt
  is spoken and it waits up to 30 s for Yes/No on screen
  (`answer_confirmation()`). Whichever answer comes first wins.
- **Re-decode before giving up**: if the transcript routes to nothing, the same
  audio is re-decoded by the larger model before the assistant asks the user to
  repeat.
- **Asking again, but not forever**: an unclear utterance gets *"Sorry — say
  that again?"* and an open microphone; after two misses it says *"I didn't
  catch that one"* and stops asking.
- **Follow-up window**: for `assistant.followup_sec` (6 s) after a reply, the
  next utterance needs no wake word. Because nobody said the wake word, that
  audio must either match a skill offline or be heard with decoder confidence
  ≥ 0.75 before it may reach the model; otherwise it is discarded silently. At
  most three follow-ups chain before the wake word is required again.
- **Modes** (`assistant.mode`): `normal` (rules, then model), `fast` and
  `offline` (rules only), `deep` (higher model effort), `silent` (replies are
  shown, not spoken). A mode never adds or removes a skill.

### 5.4 Audio front end

```
microphone · 16 kHz mono · 512-sample blocks (32 ms)
   │
   ▼  AudioCapture: callback copies blocks into a queue (nothing else on the realtime thread)
listen thread
   ├─ every 8th block ─────────────────────────▶ LEVEL event (HUD waveform)
   ├─ 600 ms pre-roll ring buffer (keeps the start of a command said in one breath)
   └─ 1280-sample frames (80 ms) ─▶ openWakeWord "hey_jarvis"
                                     detection = 2 of the last 3 frames ≥ 0.30
                                     cooldown 2 s
   ▼
acknowledgement: cached spoken cue ("Yes?", "Yeah?", "जी?"), or a 140 ms chime
   (microphone frames are dropped while it plays, so the cue isn't transcribed)
   ▼
SpeechSegmenter over Silero VAD (512-sample frames, threshold 0.5)
   end on 650 ms of trailing silence — 1300 ms while little speech has happened,
   so "chrome… kholo" isn't cut in half; min speech 200 ms; max 15 s;
   give up after 6 s with no speech
   optional Smart Turn v3.2 (vad.turn_detector: smart_turn, off by default):
   at 200 ms into a pause, score the last 8 s; "complete" ends the turn early —
   never later than the silence rule would have
```

Smart Turn ships off because the measurements in `audio/turn.py` (synthetic
speech only) showed it weak on short Hindi commands — it would end
*"सना को मैसेज भेजो कि"* before the message. `--eval` with real recorded clips
is the gate for switching it on.

Supporting pieces:

- **Device choice** (`capture.preferred_input_device`): with no device
  configured, virtual inputs such as DroidCam, Stereo Mix and VB-Audio are
  skipped.
- **Fallbacks**: if the wake-word models can't load, `NullWakeWord` leaves the
  hotkey and HUD button working; if Silero can't load, an RMS energy VAD with
  an adaptive noise floor takes over.
- **Health**: `microphone_health()` reports whether the stream is open, why
  not, the recent peak level, overflow counts and a "too quiet" flag, which the
  HUD turns into a plain-language warning.
- **Tuning**: `--tune-wake-word` measures the wake-word score of your own
  voice and of your silent room, and recommends a threshold between the two
  (`audio/wake_tune.py`).

### 5.5 Speech recognition

`stt.create_transcriber()` builds three layers, each reached only when the one
before it came up short:

```
FallbackTranscriber
 ├── TieredTranscriber
 │     ├── fast:     LocalWhisper("base",  int8, beam 3, 4 CPU threads)
 │     └── accurate: LocalWhisper("small", int8, beam stt.accurate_beam_size)
 │           transcribe(escalate=False) runs the fast pass only;
 │           second_pass(audio, first) is the old decision, deferred:
 │           the accurate pass below 0.62 confidence (clips ≥ 0.45 s),
 │           best of the two; escalate() reuses a cached accurate decode
 └── LazyCloudTranscriber  (OpenAI or Deepgram)
       consulted only if a key is set and BOTH local passes came back
       empty; reads the current key per call
```

**Route-gated escalation** (`stt.escalation: route`, the default; `stt/policy.py`).
Measured on this machine's own log, 92 % of utterances paid for both passes
(fast-pass confidence on real speech averages ~0.3, far below 0.62), costing
5–9 s each. The orchestrator now runs the fast pass alone and routes it:

| Fast transcript | What happens |
|---|---|
| A **regex rule** hit on a skill whose parameters are all closed (numbers, enums, booleans — read from the type hints), or an app name the app index is certain of | Accepted as is (`fast_only=True` in the turn log) |
| Anything else — free text (messages, reminders, searches), a fuzzy example match, no match | `second_pass()` — exactly the old result — then on as before |
| A follow-up (no wake word) | Fast pass only; it routes or is discarded |
| A confirmation answer | Fast pass; the second pass only if it is neither a clear yes nor a clear no |

In the logged turns the accurate pass never chose a different skill or
argument for a closed-parameter rule hit, which is why those are safe to
accept; free-text skills always get the second opinion, because their words
reach other people. `stt.escalation: confidence` restores the old behaviour.

Before decoding, `audio/enhance.condition()` prepares the clip: an 80 Hz
high-pass removes rumble, gain moves the speech toward an RMS of 0.1
(−20 dBFS, capped at 20×, with a 0.97 peak limiter), and 0.25 s of silence is
added at each end so Whisper doesn't drop the first phoneme.

Guards against Whisper's failure modes (`stt/base.py`, `stt/local_whisper.py`):

- **Vocabulary hint**: the names of the first 14 indexed apps are passed as a
  prompt, so proper nouns like "Obsidian" are recognised.
- **Hallucination filter**: text Whisper invents from silence is discarded, and
  repetition loops are detected.
- **`short_answer` mode** for confirmations: "haan", "ji" and "ok" are on the
  hallucination list, so confirmation answers use a separate prompt that keeps
  them.
- **Confidence** is `exp(mean token log-probability)`; a clean short command
  scores about 0.75–0.9.

### 5.6 Language handling

Whisper often returns Hindi in Devanagari and Hinglish in Roman script.
[nlu/normalize.py](../engine/jarvis/nlu/normalize.py) transliterates
Devanagari to Roman, lower-cases, strips punctuation and filler, and
canonicalises spellings, so one rule covers *"open chrome"*, *"chrome kholo"*
and *"क्रोम खोलो"*. It also parses numbers written in digits, English or Hindi
(*"pachaas"* → 50).

`detect_language()` decides which language to **reply** in, in this order:
Devanagari present → distinctive romanised Hindi words (*kholo*, *kitna*,
*karo*) → a confident Whisper language label (including languages Hindi is
mistaken for) → distinctive English words → the language of the previous turn.
`assistant.default_reply_language` can pin one language instead.

### 5.7 Routing: rules, then examples, then the model

`nlu.rules.route()` is offline and runs in well under a millisecond:

| Tier | How | Confidence | `via` badge |
|---|---|---|---|
| 1. Regex rules | `RULES` — ordered patterns over normalised text, built from a shared `VERBS` table that lists every Hindi/English/Hinglish synonym (longest first). Each intent declares both word orders. Builders extract arguments (app, level, minutes, recipient, message body taken from the *raw* text). | 95 | `rule` (*fast*) |
| 2. Example matching | `rapidfuzz.token_sort_ratio` against every skill's declared `examples`, threshold `brain.rules_threshold` (70). Requires a shared content word; refuses direction-ambiguous pairs (volume up/down, brightness up/down…) unless a distinguishing word is present; never used for skills with required or numeric parameters. | score | `example` (*local*) |
| 3. LLM brain | Everything else (see §5.8). | — | `llm` |

Before routing, `_handle()` checks for a stop request (*"stop"*, *"cancel"*,
*"ruko"*…) while a turn is running, and resolves pronouns from the turn
memory: *"tell her I'll be late"* becomes a message to the contact just
mentioned, and *"close it"* closes the app just opened.

Each routed command publishes one decision record — intent, confidence, risk
tier, execution path — as part of the `action` event.

### 5.8 The LLM brain and providers

[nlu/llm.py](../engine/jarvis/nlu/llm.py) owns the prompt and conversation
history; [llm/](../engine/jarvis/llm/) owns everything provider-specific.

**Before a request is made**, the orchestrator checks, in order: the mode
allows the model → a key exists (otherwise it says so and publishes
`needs_key`, which opens Settings) → `network` consent is granted → the
connectivity check passes. Each failure produces a specific spoken
explanation instead of a generic error.

**The request**:

- *System prompt* — stable, so providers can cache it (Anthropic gets an
  explicit `cache_control: ephemeral` marker). It tells the model it is a
  spoken assistant (short replies, no markdown), to answer in the detected
  language (Devanagari for Hindi), to call tools for actions and just answer
  for questions, and lists up to 120 installed app names.
- *User turn* — a language tag (`[reply in Hindi, Devanagari script]`), a live
  context note (time, focused window, battery, what was just acted on), with
  the `memory` permission the remembered facts that share words with this
  utterance (at most 8, 800 characters, on a line of their own), then the
  user's words.
- *Tools* — `registry.tool_schemas()`: one JSON schema per non-hidden skill,
  generated from the function signature.
- *History* — the last `history_turns` (6) exchanges. Tool-use turns are
  stored as a plain sentence (*"Done: open app chrome."*) so later turns can
  refer back to them.

**The response** is normalised to a `Completion` (tool calls, text, refused).
Each tool call runs through `registry.execute()` exactly as a rule match
would. If the model acted, the skills' own replies are spoken; if it only
talked, its text is spoken.

**Streaming** (`brain.stream`, on by default). When the reply will be spoken
(a voice turn, or a HUD command with `speak=True`), `Brain.interpret()` is
handed an `on_event` sink and calls `Provider.stream()` instead of
`complete()`: the same request, returning the same `Completion`, but emitting
`StreamEvent("text", …)` as text arrives and `StreamEvent("tool")` the moment
a tool call begins. Thinking/reasoning is never emitted. A `CancelToken` hook
closes the connection from whichever thread cancels (the SDK stream's
`close()`, or `urllib3`'s socket `shutdown()` for the SSE adapters), and the
call raises `Cancelled` — a cancelled turn is never written to the history. A
stream that ends without its finish marker is a lost connection (kind
`network`), never a short reply: the tail might have been a tool call's
arguments. A stream that fails *before any event* with a non-network error —
OpenAI refuses to stream some models to unverified organisations — is asked
again with `complete()`, and that provider/model is not streamed again this
session.

**Pictures** — `Brain.ask_about_image()` sends one screen picture and a
question with no tools and no history. The image travels as an
Anthropic-shaped block (`llm.base.image_block`) that each adapter converts —
an OpenAI data URL, Gemini `inline_data` — and a model that can't take images
is classified as kind `model` with "pick a vision-capable model".

**Providers** (one `Provider` record each, registry in `llm/__init__.py`):

| Provider | Transport (whole · streamed) | Default model in code |
|---|---|---|
| Anthropic | `anthropic` SDK `messages.create` · `messages.stream`; adaptive thinking, `effort` from config | `claude-opus-5` |
| OpenAI | `requests`, `/chat/completions` · same with `stream: true` (SSE) | `gpt-4o-mini` |
| Groq | same adapter, Groq base URL | `llama-3.3-70b-versatile` |
| DeepSeek | same adapter | `deepseek-chat` |
| Mistral | same adapter | `mistral-large-latest` |
| Gemini | `requests`, REST `generateContent` · `streamGenerateContent?alt=sse` | `gemini-flash-latest` |

Every `complete()` and `stream()` accepts `**_`, so an argument the Brain adds
later can never become a `TypeError` that takes a provider offline;
`tests/test_provider_contract.py` reads the Brain's calls from its syntax tree
and binds them against every provider.

Thinking stays on for Anthropic on purpose: with it disabled, the model can
emit a tool call as plain text that never runs. Errors are classified into
`key`, `model`, `quota`, `network`, `provider` or `other`, and every message is
passed through `security.redact()` because providers quote rejected keys back.
An unknown provider id is rejected rather than silently mapped to a default,
so a key is never sent to the wrong company. Each model carries a speed badge
(*fastest*, *balanced*, *most capable*) derived from its name.

### 5.9 The skill registry — one decorator, three consumers

Every capability is a plain function with a `@skill(...)` decorator
([skills/registry.py](../engine/jarvis/skills/registry.py)). That one
declaration feeds:

1. the **offline router** (via `examples`),
2. the **LLM tool schema** (via the type hints and `params`), and
3. the **permission gate** (via `risk`, and the capability derived from
   `category`).

Skills return `ok(en, hi, **data)` or `fail(en, hi, **data)`, so the reply
exists in both languages and the orchestrator picks one. The `data` dictionary
(the app opened, the contact messaged) feeds the turn memory.

`registry.execute(name, args, ctx)` is the **single chokepoint** for every
action, whatever its source:

```
unknown skill? ──▶ refuse + audit
coerce args to annotated types ("50" → 50; unknown args dropped)
capability consented?           ── no ──▶ "I don't have permission to use …" + audit
needs network and offline?      ── yes ─▶ "The weather needs the internet …" + audit
prepare (if declared)           ── may refuse before any question is asked
dry run?                        ── yes ─▶ describe, don't run + audit
risk gate (effective tier)      ── denied ▶ "Cancelled." + audit
run the function (Cancelled is re-raised; other exceptions become a friendly failure)
audit the outcome
```

**`prepare`** resolves what the user meant *before* the confirmation, so the
question names what will actually happen (*"Send “hi” to Sana Ahmed on
WhatsApp?"*, *"Forget “My sister's name is Sana”?"*, *"Send a picture of
“Inbox – Outlook” to Anthropic (Claude)?"*), and refuses requests that cannot
succeed before the user sits through a prompt. It may only look things up.
Keys it adds that start with `_` (`_prompt_en`, `_app_label`) feed the prompt
only and never reach the skill or the audit log; what the skill must act on
exactly — the confirmed window, the confirmed fact — goes in
`ctx.prepared`, which the model cannot set and which is emptied at the start
of every `execute()`.

**`private=True`** (the memory skills) audits the skill name and its argument
*names* only: no values, no transcript, no reply — otherwise the plain-text
audit log would hold a readable copy of the encrypted memory.

`SkillContext` (language, transcript, source, dry-run flag, signed-in account,
recent referents, `prepared`) is injected into any skill that asks for it and
is never part of the tool schema.

### 5.10 Skill catalogue

**87 skills in 17 categories**, loaded from 17 modules by `skills.load_all()`.
By risk tier: **69 safe, 11 confirm, 7 critical**. Eight declare
`needs_network`; four are hidden from the model's tool list — `open_file`,
`open_url`, and `answer_question` / `translate_text`, which the model does in
its own reply (offering them as tools made it call itself a second time; the
offline "translate …" rules still reach `translate_text`).
`python -m jarvis --list-skills` prints them all with example phrasings.

| Category | Skills | Gated |
|---|---|---|
| apps (5) | `open_app`, `close_app`, `switch_to_app`, `list_running_apps`, `refresh_app_index` | `close_app` confirm |
| windows (7) | `minimize_window`, `maximize_window`, `close_window`, `minimize_all`, `snap_window`, `switch_desktop`, `list_windows` | `close_window` confirm |
| system (7) | `lock_screen`, `sleep_pc`, `shutdown_pc`, `restart_pc`, `cancel_shutdown`, `sign_out`, `empty_recycle_bin` | shutdown, restart, sign-out, empty bin critical |
| audio (7) | `set_volume`, `volume_up`, `volume_down`, `mute_audio`, `unmute_audio`, `get_volume`, `set_app_volume` | — |
| media (4) | `media_play_pause`, `media_next`, `media_previous`, `media_stop` | — |
| display (6) | `set_brightness`, `brightness_up`, `brightness_down`, `get_brightness`, `toggle_night_light`, `open_display_settings` | — |
| device (8) | `get_battery`, `get_system_status`, `get_time`, `get_date`, `toggle_wifi`, `toggle_bluetooth`, `get_network_status`, `open_settings` | Wi-Fi, Bluetooth confirm |
| files (7) | `take_screenshot`, `open_folder`, `search_files`, `read_clipboard`, `copy_to_clipboard`, `type_text`, `open_file` | `type_text` confirm |
| productivity (9) | `set_timer`, `set_alarm`, `list_timers`, `cancel_timers`, `add_reminder`, `list_reminders`, `clear_reminders`, `add_note`, `list_notes` | `clear_reminders` confirm |
| knowledge (5) | `answer_question`, `translate_text`, `summarize_clipboard`, `get_weather`, `get_news` | — (all need network) |
| web (4) | `open_website`, `web_search`, `youtube_search`, `open_url` | — |
| messaging (3) | `send_message`, `compose_email`, `add_contact` | send, compose critical |
| camera (3) | `open_camera`, `take_photo`, `open_photos` | `take_photo` confirm |
| calls (2) | `answer_call`, `decline_call` | both confirm |
| memory (4) | `remember_fact`, `recall_facts`, `forget_fact`, `forget_all_memory` | forget confirm, forget-all critical; all `private` |
| vision (1) | `look_at_screen` | confirm (needs network) |
| general (5) | `acknowledge`, `greet`, `acknowledge_thanks`, `never_mind`, `who_are_you` | — |

How the more involved skills work:

- **Apps** — [app_index.py](../engine/jarvis/app_index.py) merges six
  sources: Start Menu shortcuts, Desktop shortcuts, install directories, Store
  apps (`Get-StartApps`, launched by AUMID), the App Paths registry, and web
  aliases ("youtube" is a site). Names are fuzzy-matched on whole words, a
  spoken alias belongs to exactly one program, and "the browser" resolves to the
  user's actual default browser.
- **Volume and brightness** — per-app and system volume through Windows Core
  Audio (`pycaw`/`comtypes`); brightness through WMI.
- **Messaging** — `send_message` picks the app (named in the sentence, or
  `messaging.default_app`) and resolves the recipient against imported and
  saved contacts with deliberately strict fuzzy matching — in its `prepare`
  step, so the confirmation names the contact and app it found, and an empty
  message, a tie or an empty address book fails before any prompt. After a
  yes it sends through Gmail's API for email addresses or opens a deep link
  (WhatsApp, SMS, Telegram, Signal, Slack, Google Chat) and presses Enter only
  after confirming the messaging app holds focus (`messaging.auto_send`).
  Contacts can be imported from Settings (`.csv` / `.vcf` / Windows Contacts).
- **Memory** — facts only on request, stored per account by
  [memory.py](../engine/jarvis/memory.py), DPAPI-encrypted (no DPAPI: memory
  only, and the reply says so). Matching is by shared content words in the
  router's own normalisation (so Devanagari and romanised Hindi meet), with
  fuzzy word matching for Whisper's loose Hindi spelling.
- **Looking at the screen** — [screen.py](../engine/jarvis/screen.py) picks
  the topmost real window not owned by the engine or the desktop app (so never
  the HUD), captures it with `PrintWindow(PW_RENDERFULLCONTENT)` (an `mss`
  region grab if it renders black), downsizes to 1568 px and encodes a JPEG in
  memory. Nothing is written to disk; a `screen_share` event drives a red HUD
  chip for exactly as long as the request runs.
- **Calls** — finds the ringing WhatsApp, Teams, Zoom or Meet window, brings it
  forward, confirms it has focus, and only then sends the accept or decline key.
- **Camera** — opens the webcam with OpenCV, discards eight frames while
  exposure settles, saves one JPEG to `Pictures\Jarvis`, and always releases
  the device.
- **Timers and reminders** — persisted in the JSON store, restored at startup,
  and announced out loud through `announce.py`.
- **Power** — shutdown and restart run on a 15-second delay that
  `cancel_shutdown` can stop.

### 5.11 Permissions: consent, risk tiers and the audit log

[permissions.py](../engine/jarvis/permissions.py) answers two separate
questions, in this order:

**1. Consent — may Jarvis touch this part of the machine at all?** Eighteen
capabilities: `microphone`, `speaker`, `camera`, `screen_capture`, `files`,
`clipboard`, `input_synthesis`, `app_control`, `window_control`,
`system_power`, `system_settings`, `device_status`, `shell`, `network`,
`administrator`, `messaging`, `memory`, `screen_vision`. Each skill maps to one
through its category, with per-skill overrides (screenshots →
`screen_capture`, clipboard skills → `clipboard`, `type_text` →
`input_synthesis`, web skills → `network`, `look_at_screen` →
`screen_vision`…). `screen_vision` is deliberately not `screen_capture`: that
one (on by default) saves screenshots locally, and stretching it to "send my
screen to a cloud model" would be consent nobody gave. Shell access is
enforced separately inside `winutil.run()`, the single place the engine starts
processes. The desktop app's permission screen writes the decision; the engine
enforces it. **No consent record means "not asked"**: a bare `python -m jarvis`
treats that as consent and allows everything, but an engine launched by the
desktop app (`security.session_required`) denies everything until the screen
has been answered — and the app keeps the engine locked meanwhile, so the
microphone never opens before the user has chosen. In the desktop manifest,
clipboard, typing, administrator, messaging, camera, memory and screen vision
default to off; a capability added later reads as off until switched on.

**2. Risk tier — should it ask before doing this particular thing?**

| Tier | Behaviour | Examples |
|---|---|---|
| `SAFE` | Runs immediately | open an app, volume, sleep, lock, any query |
| `CONFIRM` | Asks out loud and needs a clear yes (skipped if `confirm_tier_enabled: false`) | close an app or window, typing, Wi-Fi, taking a photo, answering a call, looking at the screen, forgetting a fact |
| `CRITICAL` | Always asks (unless `allow_critical_without_confirm: true`) | shutdown, restart, sign out, empty the bin, send a message or email, forget everything |

`permissions.risk_overrides` re-tiers a skill per machine (for example
`sleep_pc: confirm`); an unrecognised value is ignored, so a typo can never
downgrade a critical action. Confirmation is spoken by `_confirm_by_voice()`
and accepts only a clear yes (`nlu/confirm.py`). A voice turn listens for up
to 12 s — on the listen thread only, the one reader of the microphone; the
answer is decoded once by the fast model when it is a clear yes or no. A
typed (HUD) turn never reads the microphone: it shows Yes/No buttons and waits
up to 30 s for a `confirm_answer` over the WebSocket. An on-screen answer wins
over a spoken one. In `--text` mode it prompts on the terminal; with no
confirmer installed, gated actions are refused.

**Audit log** — every execution attempt, allowed or refused, appends one JSON
line to `logs/audit.jsonl` (timestamp, action, risk, args, allowed, ok,
detail, source, transcript, account). For a `private` skill the arguments are
recorded as names only and the transcript and reply are left out. The HUD's
Activity tab reads it through `GET /audit`.

### 5.12 Supporting services

| Module | Role |
|---|---|
| `context.py` — `TurnMemory` | Remembers the last thing of each kind acted on (contact, app…) for 5 minutes, in memory only. Substitutes person pronouns into the text and, narrowly, "close it"; everything else is passed to the model as context. |
| `cancel.py` | One cancellation token per turn (`control.turn()`), checked before every skill and between a model's actions — never mid-action, so a message isn't half-sent. `on_cancel()` hooks close a streamed model request from the cancelling thread. |
| `memory.py` — `MemoryStore` | Long-term facts: per account, DPAPI-encrypted, atomic writes, 200 facts × 300 characters; `relevant()` picks the facts that share words with an utterance. |
| `screen.py` | Target-window choice (never Jarvis's own), `PrintWindow` capture with DPI awareness, `mss` fallback, in-memory JPEG. |
| `reply_stream.py` | `SentenceAssembler` (a sentence is released only when text follows its full stop, so "4.5" is never cut; short openers merged; soft cap 160/220 chars for Hindi without a danda) and `StreamedReply` (assembler → `voice.trim_stream` → `reply_delta` events + a queue the speaking thread drains). |
| `evaluate.py` | The evaluation harness behind `--eval-phrases`, `--record-eval`, `--eval` and `--log-stats`. |
| `metrics.py` — `TurnTimer` | Times each stage (`wake`, `record`, `stt`, `route`, `act`, `brain`, `tts`) plus endpointing statistics; logs one line per turn and publishes a `timing` event shown in the HUD footer. |
| `voice.py` | Adjusts wording after every decision — removes English filler such as "Sure! I'd be happy to…", adds a short confirmation when a skill acted silently. It cannot change which action runs, and it leaves Hindi untouched. |
| `net.py` | TCP probe to `1.1.1.1:53` / `8.8.8.8:53`, cached; assumes online when unsure; a network-shaped model failure invalidates the cache. Supplies the bilingual "needs the internet" messages. |
| `resolve.py` | The shared candidate → score → floor → decide pipeline behind app and contact resolution; contacts use stricter thresholds because a wrong message can't be taken back. |
| `contacts.py` | Imports Google/Outlook/WhatsApp CSV, vCard and Windows Contacts; manual entries win collisions; remembers which "Sana" you meant after asking once. |
| `winutil.py` | Every subprocess uses `CREATE_NO_WINDOW` (no console flashes); window enumeration, focus, `WM_CLOSE`, key chords, `.lnk` resolution, and elevation via UAC for actions that need Administrator. |
| `store.py` | Tiny JSON-file store under `store/` — hand-editable, survives restarts. |
| `logging_setup.py` | Rotating UTF-8 log file; forces UTF-8 so Devanagari never crashes the audio thread on a cp1252 console. |

### 5.13 Text-to-speech and playback

`tts.create_speaker()` tries backends in order: **Edge** (neural Hindi and
English voices, network required) → **SAPI** (offline; English-only unless the
Windows Hindi language pack is installed) → **NullSpeaker** (silent). The voice
is chosen per reply from the detected language. Edge also keeps SAPI as a
*runtime* fallback: if a synthesis fails (offline, or Microsoft rejecting an
outdated client with HTTP 403), whatever was not yet said is spoken by the
Windows voice instead of the reply going silent. SAPI keeps one COM voice per
thread.

A reply plays through **one player session** — one `OutputStream`
(`latency="low"`) opened by `begin()`, fed sentence by sentence with
`enqueue()` (with a 150 ms gap between sentences), closed by `finish()`.
`is_playing` stays true across those gaps, so barge-in works while the next
sentence is still being synthesised, and `last_started_at` is stamped when the
first real samples are written, so the `tts` stage measures audible sound. The
first sentence is **streamed**: Edge's MP3 frames are decoded as they arrive
(`tts/stream_decode.py`: PyAV `CodecContext.parse`, plus a gate that drops the
leading padding and holds quiet stretches until sound proves them a pause);
each later sentence is synthesised whole while the one before it plays.

A **streamed model reply** reaches the speaker the same way:
`Speaker.speak_stream(sentences)` consumes the `StreamedReply` queue — the
first sentence plays while the model is still writing the rest. Earcons keep a
separate one-shot path and can't be interrupted. After speaking, the capture
queue is drained so the assistant never transcribes its own voice.

---

## 6. The desktop app (Electron + React)

### 6.1 Main-process modules

| Module | Responsibility |
|---|---|
| `main.ts` | Single-instance lock; OS sandbox for all renderers; window (400×560 HUD, 460×660 gate screens, frameless, always-on-top, bottom-right of the screen); tray menu; `Ctrl+Alt+J` hotkey; all IPC handlers (including the contacts import file dialog); the screen gate; boot sequence; `syncEngineState()`, which keeps the engine locked until the permission screen has been answered *and* (when sign-in is required) the session is ready |
| `engine.ts` | Picks a free port (8756–8765); mints a 32-byte API token per launch; spawns the engine (`.venv\Scripts\python.exe -m jarvis` from source, `resources\engine\jarvis-engine.exe` when packaged); polls `/health` every 400 ms for up to 15 minutes (a first run downloads models); writes redacted engine output to `engine.log`; wraps every authenticated API call |
| `auth/firebaseAuth.ts` | Firebase Authentication over REST using `fetch` — sign-up, sign-in, email verification, account lookup, password reset, token refresh, TOTP enrolment and MFA sign-in |
| `auth/session.ts` | The sign-in gate state machine, refresh scheduling and encrypted persistence of the refresh token |
| `llmKeys.ts` | The user's provider, model and API keys (LLM and cloud speech), encrypted per Firebase uid |
| `consent.ts` | The 18-entry capability manifest (bilingual text, recommended defaults, linked Windows privacy setting) and the store for the user's answers; kept in lockstep with `Capability` by `test_the_permission_screen_lists_exactly_the_engines_capabilities` |
| `config.ts` | Reads `desktop/.env` (source) or `resources/app.env` (packaged); decides `firebaseConfigured`, `requireAuth`, `twoFactorRequired` and the 7-day offline grace |
| `preload.ts` | The only bridge from pages to the main process (§7.4) |
| `log.ts` | `desktop.log`, because a packaged GUI process has no console and no DevTools |

### 6.2 The screen gate

The window shows exactly one of three pages, chosen by `requiredScreen()`:

```
permissions not yet answered ───────────────▶ consent.html
auth required and session not "ready" ──────▶ auth.html
otherwise ──────────────────────────────────▶ index.html (HUD)
```

Navigations are queued through one promise chain so overlapping loads can't
abort each other. Each screen is a separate page rather than a client-side
route, so leaving the HUD tears down its WebSocket and timers. Closing the
window hides it to the tray; only **Quit** (tray or HUD) stops the assistant.
"Start with Windows" registers a login item that starts hidden with `--hidden`.

### 6.3 Sign-in

Accounts are self-serve; the gate is:

```
signed-out ─▶ sign up / sign in ─▶ needs-verification ─▶ needs-2fa ─▶ ready
                                   (email link)          (TOTP enrol
                                                          or 6-digit code)
```

- Firebase is called over REST from the **main process**; the renderer never
  holds a credential.
- The refresh token is stored in `session.bin`, encrypted with
  `safeStorage`. If the OS can't encrypt, nothing is written.
- Every launch refreshes against Firebase, so a disabled or revoked account
  stops working within one refresh cycle. The ID token is refreshed five
  minutes before it expires, and each refresh re-unlocks the engine with a new
  TTL.
- **Offline**, the last verified session is reused for up to 7 days
  (`offline-expired` after that).
- TOTP needs Firebase Identity Platform on the **Blaze** plan. The enrolment
  QR code is rendered locally so the shared secret never goes to a third-party
  service.
- With no Firebase config (or `JARVIS_REQUIRE_AUTH=false`) the gate state is
  `unconfigured` and the app runs unlocked, saying so on screen.

### 6.4 API keys (bring your own key)

The installer ships no API key. Keys are entered in **Settings**, validated by
the engine (it lists the provider's models, then sends a 4-token probe, and
substitutes a working model if the requested one is retired), and only then
stored, encrypted, in `keys-<uid>.bin`. The renderer can set a key and ask
whether one exists — **no IPC call returns a key**. Keys are pushed to the
engine in memory on every unlock, and pushed as empty strings on sign-out.

### 6.5 Renderer

- **Three Vite entry points** — `index.html` (HUD), `auth.html`,
  `consent.html` — built to `renderer-dist/` with relative asset paths so they
  load over `file://`, with source maps (errors are forwarded to
  `desktop.log`).
- **Content Security Policy** on every page: `default-src 'none'`,
  `script-src 'self'`, connections only to `http://127.0.0.1:*` and
  `ws://127.0.0.1:*`.
- **`useEngine.ts`** — one WebSocket (token in the subprotocol list),
  reconnecting every 1.5 s; reduces engine events into the state, level,
  conversation turns (up to 200), last-turn timing and the screen-share chip;
  grows one bubble per streamed reply from `reply_delta` events and settles it
  with the final `reply` of the same `reply_id`; re-reads `/status` shortly
  after state changes; sends typed commands with `POST /command` and
  confirmation answers as `confirm_answer` over the socket.
- **HUD** — the Orb (driven by the live microphone level, so a still ring
  means the mic hears nothing), a status line, a red *"Jarvis is looking at
  …"* chip while a screen picture is on its way to the model, and four tabs:
  **Chat** (turns with `rule` / `example` / `local` / `AI` badges, re-decode
  corrections, and Yes/No buttons on a pending confirmation), **Skills** (from
  `GET /skills`), **Activity** (from `GET /audit`) and **Memory** (from
  `GET /memory`: search, per-fact delete, "Forget everything" with an inline
  confirm). The footer shows the last turn's total latency and its per-stage
  breakdown.
- **Settings** — provider and model picker with speed badges, key entry and
  validation, optional cloud speech key, contacts import (`.csv` / `.vcf` /
  Windows Contacts — the main process opens the file dialog, only the path
  crosses to the engine), permissions, and theme.
- **MicCheck** — a setup step that asks you to say the wake word and shows
  whether audio arrived and what was understood.
- **Theme** — system, light or dark, stored in `localStorage` and applied
  before first paint.

### 6.6 Electron hardening

`contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`,
`webviewTag: false`, `app.enableSandbox()`; every Chromium permission request
and check is denied; new windows are denied and only `http(s)` links open, in
the system browser; navigation away from `file://` is blocked; the global
hotkey is unregistered on quit.

---

## 7. The interface between the two

### 7.1 HTTP endpoints (`server.py`)

All routes except `/health` require `Authorization: Bearer <token>`. Command
routes also return **423 Locked** while a session is required but not
unlocked.

| Method & path | Purpose | Notes |
|---|---|---|
| `GET /health` | Liveness for the desktop app's boot poll | Public; returns `{ok, state}` only |
| `GET /status` | State, language, skill count, LLM and speech selection (never the key), wake-word availability, microphone health, session, consent | — |
| `GET /state` | Current state and language | — |
| `GET /skills` | Skills by category with risk, capability and examples | — |
| `GET /audit?limit=` | Most recent audit records (max 500) | — |
| `GET /session` · `POST /session/unlock` · `POST /session/lock` | Read, open or close the session; unlock/lock also resume or pause the microphone; lock drops the decrypted memory cache | `ttl_sec` defaults to 3600, minimum 60 |
| `GET /consent` · `POST /consent` | Read or replace the consent record; re-evaluates the microphone | — |
| `GET /llm` · `POST /llm` | Providers and current selection; set provider, model, key (`api_key` omitted = keep, `""` = forget) | Key held in memory only |
| `POST /llm/validate` | Prove a key works; returns the model to save | 12 per minute |
| `POST /llm/models` | List a provider's chat models (falls back to the known list) | 12 per minute |
| `POST /speech` | Set the cloud speech provider and key | — |
| `POST /command` | Run typed text through `handle_text(speak=True)`: the orchestrator says the reply itself (streamed when the model answers), the response carries its text | 60 per minute; text ≤ 4000 chars; 423 when locked |
| `POST /listen` | Start listening without the wake word | 423 when locked |
| `POST /contacts/import` | Import a `.csv` / `.vcf` the user picked (`{path}`) or the Windows address book (`{windows: true}`) | 423 when locked; other file types refused |
| `GET /contacts/count` | How many contacts the address book holds | 423 when locked |
| `GET /memory` · `POST /memory/delete {id}` · `POST /memory/clear` | The Memory tab: list facts (newest first, plus whether they are persistent), delete one, delete all | 423 when locked; works with the memory permission off, so switching it off never strands facts |
| `WS /ws` | Event stream plus client messages | See below |

### 7.2 WebSocket protocol

- **Handshake**: `new WebSocket(url, ["jarvis.bearer", token])`. The server
  requires exactly that subprotocol followed by a matching token, and an
  `Origin` of `null` or `file://` (or none); anything else is closed with code
  1008.
- **On connect**: the current state, then the last 25 events from history, so
  a HUD that connects late renders immediately. `level` and `reply_delta` are
  never kept in history (the final `reply` repeats a streamed reply whole).
- **Client → engine**: `{"type":"command","text":…}` (run as its own task, so
  the socket keeps reading while the command waits for a confirmation),
  `{"type":"confirm_answer","approved":true|false}` (ignored unless a question
  is open; refused while locked), `{"type":"listen"}`,
  `{"type":"stop_speaking"}` (silences the reply — including one still being
  written — without cancelling the turn).
- **Back-pressure**: each subscriber has a 256-event queue; a slow HUD loses
  its oldest events rather than stalling audio.

### 7.3 Event types (engine → HUD)

| `type` | Payload highlights | Emitted when |
|---|---|---|
| `state` | `state`, `follow_up`, `prompt` | Every state transition |
| `level` | `level` (0–1) | Every 8th audio block (~4 per second); not kept in history |
| `transcript` | `text`, `language`, `confidence`, `accuracy`, `truncated`, `corrected` | After STT (again with `corrected` after a re-decode) |
| `action` | `skill`, `args`, `via`, `decision` | Before a skill runs |
| `reply` | `text`, `language`, `via`, `spoken`; for a streamed reply also `reply_id`, `streamed` | When a reply is spoken (or shown, in silent mode); for a streamed reply, once the stream ends, with all of it |
| `reply_delta` | `reply_id`, `index`, `text`, `language`, `spoken` | Each sentence of a streamed model reply as it is released; not kept in history |
| `screen_share` | `active`, `target` (the window title, or "your screen") | Around a "look at my screen" request — on before the capture, off when it ends, failures included |
| `confirm_request` / `confirm_result` | `prompt`, `risk` / `approved`, `heard` | Around a gated action |
| `timing` | `total_ms`, `stages_ms`, `via`, `skill` | When a turn finishes |
| `needs_key` | `reason`, `transcript` | The model was needed and no key is set |
| `cancelled` | `reason`, `was_running` | A turn was stopped |
| `error` | `message` | Microphone, transcription or model failures |
| `log` | `message` | Notable moments (wake word detected, asked for a repeat) |

### 7.4 IPC (preload → main)

`preload.ts` exposes five namespaces on `window` through `contextBridge`:

| Namespace | Calls | Events |
|---|---|---|
| `jarvis` | `info()` (engine URL, WS URL, **API token**, hotkey, log path), `listen`, `minimize`, `hide`, `quit`, `pin`, `openLog` | `onStatus`, `onLog`, `onError` |
| `auth` | `config`, `status`, `signIn`, `signUp`, `submitCode`, `beginTotp`, `resendVerification`, `resetPassword`, `recheck`, `signOut` | `onChange` |
| `ai` | `info`, `setLlm`, `setSpeech`, `validate`, `models`, `forget` — write-only for secrets | — |
| `consent` | `list`, `save`, `openOsSettings`, `osStatus` | — |
| `contacts` | `importFile()` (main opens the file dialog; only the chosen path goes to the engine), `importWindows()`, `count()` | — |

Every subscription returns an unsubscribe function, so React effect cleanups
remove their listeners.

---

## 8. Security model

The engine's API can shut the machine down, type into windows and send
messages, so it is protected in layers:

| Layer | Mechanism | What it stops |
|---|---|---|
| Network reach | Binds to loopback only; any other `server.host` is refused and replaced with `127.0.0.1` | Access from other machines |
| Authentication | Per-launch 32-byte bearer token, passed through the environment, compared in constant time (`hmac.compare_digest`) | Other local processes and web pages |
| Origin check | Any request with a browser `Origin` other than `null` / `file://` gets 403, even with a valid token; CORS allows only those two origins | Drive-by `fetch("http://127.0.0.1:8756/…")` from a website |
| Session lock | With `JARVIS_REQUIRE_SESSION=1`, the microphone stays shut and commands return 423 until the signed-in app unlocks; the unlock expires with the Firebase ID token | Using the assistant without a verified account |
| Consent | Capabilities checked inside `registry.execute()` and `winutil.run()`; an app-launched engine with no consent record denies everything, and the app keeps it locked until the permission screen is answered | Actions the user switched off; listening before the user has chosen |
| Risk gate | Spoken (or on-screen) confirmation for CONFIRM and CRITICAL tiers, naming what `prepare` resolved; refused when nothing can ask | Misheard destructive or outbound actions; a "yes" to something other than what will happen |
| Private data | Memory DPAPI-encrypted per account and dropped from RAM on sign-out; `private` skills keep facts out of the audit log; screen pictures only in memory, never in the conversation history | Remembered facts or screen contents leaking into readable files |
| Rate limits | 60 commands per minute; 12 key checks per minute | A script spending the user's key, or using the engine to test stolen keys |
| Secret hygiene | Keys encrypted with DPAPI; never returned over IPC; held only in engine memory; credential-shaped strings and the token are redacted from both engine and desktop logs | Key leakage through logs, crash reports or the page |
| Renderer isolation | Sandbox, context isolation, CSP, denied Chromium permissions, no in-app navigation | A page bug reaching Node or the network |
| Auditability | `audit.jsonl` records every attempt with the signed-in account | "Who asked for what" on a shared machine |

The HUD renderer does receive the API token (`window.jarvis.info()`), because
it talks to the engine directly; the boundary is that no web page can reach
the preload bridge.

---

## 9. End-to-end workflows

### 9.1 Launching the app

```
Electron main
 1. single-instance lock · sandbox · deny Chromium permissions · load consent.json
 2. create window + tray · register Ctrl+Alt+J · register IPC handlers
 3. sessionManager.restore()  → refresh against Firebase (or offline grace)
 4. show the required screen  → consent.html | auth.html | index.html
 5. boot():
      pickPort() → spawn engine with JARVIS_PORT, JARVIS_API_TOKEN,
                   JARVIS_REQUIRE_SESSION=1, PYTHONIOENCODING=utf-8
      poll GET /health every 400 ms (≤ 15 min)
 6. syncEngineState():
      POST /consent              (only once the user has answered the screen)
      if signed in (or auth not required):
         load keys-<uid>.bin → POST /llm, POST /speech
         POST /session/unlock    → engine resumes → microphone opens
      else:
         POST /llm (empty), POST /speech (empty), POST /session/lock

Engine (in parallel with 5)
   config bootstrap → load skills → build app index → restore timers
   → create TTS, wake-word cue, transcriber, wake word, VAD
   → warm up Whisper → stay IDLE with the microphone shut until unlocked
   → uvicorn serves the API
```

### 9.2 A spoken command handled offline — *"hey jarvis … chrome kholo"*

| # | Step | Component |
|---|---|---|
| 1 | Two of three 80 ms frames score ≥ 0.30 for "hey jarvis" | `audio/wakeword.py` |
| 2 | Cue plays ("Yes?"); state → LISTENING; pre-roll audio is kept | `audio/earcon.py`, orchestrator |
| 3 | Silero VAD ends the utterance after 650 ms of silence | `audio/vad.py` |
| 4 | Clip is conditioned; Whisper `base` transcribes with an app-name hint; the fast transcript routes by regex rule to `open_app` and the app index is certain of "chrome", so the `small` pass is skipped (`fast_only=True`) | `audio/enhance.py`, `stt/`, `stt/policy.py` |
| 5 | `transcript` event; language → `hi` (*kholo*) | `nlu/normalize.py` |
| 6 | `route()` → regex rule → `open_app(app="chrome")`, confidence 95, path `fast` | `nlu/rules.py` |
| 7 | `registry.execute`: `app_control` consented → SAFE → run → audit | `skills/registry.py` |
| 8 | `open_app` resolves "chrome" in the app index and launches Google Chrome | `skills/apps.py`, `app_index.py` |
| 9 | Turn memory records `app = Google Chrome` | `context.py` |
| 10 | Hindi reply, adjusted by the voice layer, synthesised with the Hindi Edge voice | `voice.py`, `tts/edge.py` |
| 11 | `timing` event (`wake · record · stt · route · act · tts`); follow-up window opens | `metrics.py` |

No network request is made apart from the Edge TTS voice.

### 9.3 A question for the model — *"explain quantum computing"*

1. Steps 1–5 as above; language → `en`.
2. `route()` finds no rule or example match → `_ask_brain()`.
3. Checks: mode allows the model → key present → `network` consented → online.
4. `brain.interpret()` sends the cached system prompt, the language tag, a
   context note (plus any remembered facts the question touches, with the
   `memory` permission) and the text, with all tool schemas — streamed
   (§5.8).
5. The model answers in prose. On the `brain-stream` thread each sentence is
   released the moment it is certainly complete, published as `reply_delta`
   (the HUD bubble grows) and spoken by the `speak-stream` thread while the
   model writes the next; the listen thread waits in `_await_brain()`, still
   hearing the wake word. When the stream ends, one `reply` event carries the
   whole answer and the turn closes when the speaking does (IDLE, follow-up
   window). The HUD badges the turn `AI`.
6. If the model calls a tool instead, its own words stop at that moment; the
   tool runs after the stream closes and the skill's reply is what is said.
7. If no key is set: *"I need an AI key for that one — I've opened settings"*,
   plus a `needs_key` event that opens Settings.

### 9.4 A gated action — *"shutdown"*

1. Rule → `shutdown_pc` (CRITICAL).
2. `registry.execute` → consent `system_power` granted → `gate.check()` →
   `_confirm_by_voice()`: state → CONFIRMING, `confirm_request` event, prompt
   spoken.
3. Spoken: `_listen_briefly()` records a short answer (500 ms end silence, up
   to 12 s) on the listen thread and transcribes it in `short_answer` mode —
   once, with the fast model, when the answer is a clear yes or no. Typed in
   the HUD: the prompt is spoken but the microphone is never read; the turn
   shows Yes/No buttons and waits up to 30 s for `confirm_answer`.
4. `is_affirmative()` accepts only a clear yes. Anything else is a no →
   *"Cancelled."* and an audit record of the refusal.
5. On yes: shutdown is scheduled with a 15 s delay; *"cancel shutdown"* stops it.

### 9.5 Sending a message — *"say hi to sana"*

1. Rule `_message` builder → `send_message(to="sana", message="hi")`. The
   message body is taken from the raw transcript, so capitals and apostrophes
   survive. A pronoun (*"tell her …"*) is replaced by the remembered contact.
2. `prepare` (before anything is asked): choose the app (named, or the
   WhatsApp default) and resolve the recipient against contacts. An empty
   message, an empty address book (*"Import your contacts in Settings…"*) or a
   tie (*"Did you mean Sana Ahmed or Sana Khan?"* — your answer is remembered
   for next time) ends here, before any prompt.
3. CRITICAL gate → *"Send “hi” to Sana Ahmed on WhatsApp?"* → yes. A name not
   in a non-empty book says what will really happen instead: *"I don't have a
   number for sana — open WhatsApp and search for them?"*
4. Email address → Gmail API (`gmail.send`) if authorised, otherwise a compose
   window.
5. Chat apps → open the deep link with the message staged → wait up to 6 s for
   the app to hold focus → press Enter (`auto_send: true`) or leave the draft.

### 9.6 A typed command from the HUD

`useEngine.send()` → `POST /command` (token, rate limit, lock check) →
`asyncio.to_thread(orchestrator.handle_text, …, source="hud", speak=True)` →
the same `_handle()` as voice. The orchestrator says the reply itself — a
model answer streamed exactly as on the voice path, anything else through
`speak_async()` — with no follow-up window, since nobody is talking; the
response carries the text. (The server used to speak the returned text as
well, which would have read every streamed answer out twice.) A gated command
is confirmed with on-screen Yes/No. The events (`action`, `reply_delta`,
`reply`, `timing`) reach the HUD through the WebSocket like any other turn.

### 9.7 Adding an AI key

```
Settings → ai.validate(provider, key, model)
   → main → engine.validateKey() → POST /llm/validate
        → provider.list_models(key)          (proves the key)
        → 4-token probe on the chosen model  (proves the model)
        → substitute a working model if the chosen one is retired
   ← { ok, model }
Settings → ai.setLlm(provider, model, key)
   → keyStore.setLlm()  → keys-<uid>.bin (safeStorage)
   → POST /llm          → engine holds the key in memory
```

### 9.8 Signing out, and revocation

Tray or HUD → `auth.signOut()` → `session.bin` removed →
`syncEngineState()` pushes empty LLM and speech keys and calls
`/session/lock` → the engine releases the microphone, refuses commands and
drops the decrypted memory facts from RAM (the next account loads its own
file). A revoked or disabled Firebase account has the same effect at the next
token refresh, because the refresh fails and the unlock TTL expires.

### 9.9 Remembering, and using it — *"remember that my sister's name is Sana"*

1. Rule (memory block, ahead of the window and app rules) →
   `remember_fact(fact="my sister's name is Sana")` — the fact taken from the
   raw transcript, in Devanagari when it was said in Devanagari.
2. `registry.execute` → `memory` consent → SAFE → `MemoryStore.add()` →
   DPAPI-encrypted `memory-<uid>.bin` (atomic write) → *"Okay, I'll remember
   that."* The audit line says `remember_fact`, `fact: (private)`.
3. Later, *"what should I get my sister for her birthday?"* goes to the model;
   `_live_context()` adds the facts sharing words with it ("sister") on their
   own line of the user turn. *"what's the weather"* carries none.
4. *"forget that my sister's name is sana"* → `prepare` finds the fact and asks
   *"Forget “my sister's name is Sana”?"*; after a yes exactly that fact (by
   id, from `ctx.prepared`) is deleted. The HUD's Memory tab can do the same.

### 9.10 Looking at the screen — *"is error ka matlab kya hai"*

1. No rule matches the free-form question; the model calls `look_at_screen`
   (rules catch the direct forms: *"look at my screen"*, *"screen pe kya hai"*).
2. `registry.execute` → `screen_vision` consent → online → `prepare`: mode
   allows the model, `network` consent, a key; picks the topmost window not
   owned by the engine or the desktop app → *"Send a picture of “Inbox –
   Outlook” to Anthropic (Claude) to answer that?"* (CONFIRM).
3. On yes: `screen_share{active: true}` (red chip) → `PrintWindow` capture of
   that window handle → JPEG in memory → `Brain.ask_about_image()` (no tools,
   no history) → `screen_share{active: false}` → the answer is spoken. The
   audit line keeps the question only.

---

## 10. Build, run, test, package

### 10.1 Development setup

Requirements: Windows 10/11, Python 3.11+ (3.14 is what it was built and tested
on), Node 20+.

```powershell
# engine
cd engine
powershell -ExecutionPolicy Bypass -File setup.ps1   # .venv, dependencies, config files, --doctor
.\run-engine.bat --doctor
.\run-engine.bat --text "chrome kholo"               # no microphone needed

# desktop
cd ..\desktop
copy .env.example .env                                # optional Firebase web config
npm install
npm start                                             # tsc + vite build, then electron .
```

When starting Electron from a tool or IDE shell, make sure
`ELECTRON_RUN_AS_NODE` is unset, or the main process crashes on startup (see
*Environment traps* in [BUGS.md](BUGS.md)).

### 10.2 npm scripts (`desktop/package.json`)

| Script | Does |
|---|---|
| `build` | `tsc` (main + preload → `dist/`) and `vite build` (renderer → `renderer-dist/`) |
| `start` / `dev` | `build`, then `electron .` (`dev` adds `--dev`) |
| `dev:renderer` | Vite dev server on port 5273 |
| `icon` | Generate `build/icon.ico` |
| `env` | Write `build/app.env` from `.env`, copying only an allowlist (Firebase web config, `JARVIS_REQUIRE_AUTH`) |
| `build:engine` | `scripts/build-engine.ps1` — freeze the engine with PyInstaller |
| `dist` | `build` → `icon` → `env` → `build:engine` → `electron-builder --win` |
| `shortcut` | Desktop shortcut; `-- -Source repo` runs from the repo, `packaged` runs the built exe |

### 10.3 Packaging pipeline

```
npm run dist
 ├─ tsc + vite build            → desktop/dist, desktop/renderer-dist
 ├─ make-icon.mjs               → build/icon.ico
 ├─ make-app-env.mjs            → build/app.env        (allowlisted public values only)
 ├─ build-engine.ps1
 │    pip install pyinstaller
 │    PyInstaller jarvis-engine.spec  (one-folder; UPX off; collect_all for
 │       openwakeword, faster_whisper, onnxruntime, ctranslate2, av, edge_tts,
 │       sounddevice, indic_transliteration, pycaw, comtypes, anthropic, cv2;
 │       hiddenimports for every skill module — globbed from the directory —
 │       the providers, the speech backends and the lazily imported modules)
 │    run jarvis-engine.exe --doctor → the build fails if this fails
 │       (including when any skill module failed to import)
 └─ electron-builder (NSIS, x64)
      extraResources: engine/dist/jarvis-engine → resources/engine
                      build/app.env             → resources/app.env
      installer shows build/permissions.txt before installing
      → desktop/release/  (~212 MB installer)
```

One-folder mode is deliberate: one-file mode unpacks the ONNX Runtime and
CTranslate2 DLLs to a temporary directory on every launch, which is slow and
a common source of load failures. Installed builds keep `config.yaml`, `.env`
and models in `%LOCALAPPDATA%\Jarvis`.

### 10.4 Tests

```powershell
cd engine
.\.venv\Scripts\python.exe -m pytest      # testpaths = tests, -q --tb=short
```

49 test files, 1,087 tests. They cover routing and rules
(`test_rules`, `test_routing_decision`, `test_mangled_transcripts`,
`test_normalize`, `test_language`), hearing (`test_vad`, `test_hearing`,
`test_stt_policy`, `test_turn_detector`, `test_wake_confirm`, `test_wake_tune`,
`test_enhance`, `test_stt_guards`, `test_earcon`), speech output
(`test_player`, `test_stream_decode`), the server and security (`test_server`,
`test_permissions` — including the consent.ts lockstep — `test_elevation`,
`test_confirm_on_screen`), LLM adapters and streaming (`test_llm`,
`test_provider_contract`, `test_llm_stream`, `test_stream_assembler`,
`test_streamed_turn`), messaging and contacts (`test_messaging*`,
`test_contacts`, `test_contact_variants`, `test_gmail_api`), memory and the
screen (`test_memory`, `test_memory_skills`, `test_screen`, `test_vision`),
turn behaviour (`test_context`, `test_cancel`, `test_turn_safety`,
`test_modes`, `test_voice`), packaging (`test_packaging`,
`test_config_defaults`), latency (`test_latency_budget` fails if routing or
resolution slows by an order of magnitude) and portability
(`test_cross_platform`). The desktop app has no automated tests in the
repository; both halves are type-checked by `npm run build`.

The evaluation harness (`--eval-phrases`, `--record-eval`, `--eval`,
`--log-stats`) is the measurement side: it is how a change to hearing or
endpointing is judged on real speech rather than argued about.

---

## 11. Extending the system

**Add a skill.** Write a function in the right `skills/*.py` module and
decorate it. It is then reachable by the rules (through `examples`), by the
model (the schema comes from the signature) and by the permission gate:

```python
@skill(
    name="open_app",
    description="Open or launch an application by name",
    risk=Risk.SAFE,
    category="apps",
    params={"app": "Name of the app, e.g. chrome, whatsapp"},
    examples=["open chrome", "chrome kholo", "whatsapp chalu karo"],
)
def open_app(app: str) -> SkillResult:
    ...
    return ok("Opening Chrome.", "Chrome khol raha hoon.")
```

Add a regex rule in `nlu/rules.py` if the skill takes arguments (fuzzy example
matches never fill arguments). If you add a **new module**, also add it to
`_MODULES` in `skills/__init__.py` — `test_packaging` fails until you do; the
spec collects skill modules from the directory. A non-skill module that is
only imported inside a function still needs a line in the spec's
`hiddenimports`, or the packaged build won't include it.

If the confirmation should name what was resolved — a contact, a window, a
stored fact — give the skill a `prepare` function (it may refuse before
anything is asked; `_`-prefixed keys feed the prompt; `ctx.prepared` carries
what the skill must act on exactly). If its arguments are personal, declare it
`private=True` so the audit log keeps only argument names.

**Add an OpenAI-compatible provider.** Add a `Flavour` (id, label, base URL,
default model, known models) to `FLAVOURS` in `llm/openai_compatible.py`, the
id to `BrainConfig.provider`, and an environment variable name in
`Selection._key_from_environment`.

**Add a capability.** Add it to `Capability` in `permissions.py` (with labels
and a category or skill mapping) **and** to `CapabilityId` and `CAPABILITIES`
in `desktop/src/consent.ts`. The two lists must stay identical —
`test_permissions` compares them. A new capability needs no consent `VERSION`
bump: an undecided grant reads as off, and users switch it on from Settings.

**Add a HUD event.** Add it to `bus.Event`, publish it where it happens, and
handle it in the `switch` in `renderer-src/src/useEngine.ts`.

---

## 12. Discrepancies found while writing this

What was found, and what became of it. The first nine came up while this
document was first written, by checking the
code against itself and its documentation. The rest were found afterwards, by
measuring this machine's own `engine.log` (230 utterances) and audit log while
weighing the improvement roadmap. All of them have since been fixed.

| # | Where | Finding | Now |
|---|---|---|---|
| 1 | `engine/jarvis-engine.spec` | `hiddenimports` listed 13 skill modules but `skills/__init__.py` loads 15 — **`camera` and `calls` were missing** from the frozen build. | The spec globs the skills directory; `--doctor` fails on any module that didn't import, and the frozen build runs it. Rebuilt: 87 skills load in the frozen engine. |
| 2 | `skills/messaging.py`, README | The confirmation named whoever the router heard, and the contact was resolved *after* the yes — a single fuzzy match onto the wrong person was confirmed under the spoken name. In the audit log, all 11 real attempts failed after the user had sat through the prompt (7 "no contact match", 2 empty messages). | `prepare` resolves before asking; the prompt names the contact and app found; empty messages, ties and an empty book fail first. Contacts import from Settings. |
| 3 | `desktop/src/consent.ts`, installer page, README | Messaging said *"Jarvis never presses send"* (it does, after a yes); Camera said *"Nothing uses this today"*. | Text matches behaviour in all three places. |
| 4 | `config.py` vs `config.example.yaml` | `VadConfig.threshold` defaulted to 0.3, the example (copied on first run) to 0.5. | 0.5 in both; `test_config_defaults` keeps the example equal to the defaults. |
| 5 | README, `nlu/llm.py` | Skill counts of 72 and 77. | 87, counted from the registry. |
| 6 | `auth/session.ts`, `config.ts` | Comments described an "admin approval" step that doesn't exist. | Corrected. |
| 7 | `engine/.env.example` | `OPENWEATHER_API_KEY`, which nothing reads. | Removed. |
| 8 | `app_index.py` | Docstring said four sources; the code scans six. | Corrected. |
| 9 | `consent.ts` | Docstring said fifteen entries. | Says "a short page" (there are now 18). |
| 10 | `main.ts`, `permissions.py` | With Firebase unconfigured, first launch **unlocked the engine while the consent screen was showing**, and the engine read "no consent record" as allow-all — microphone open and every capability allowed before the user answered. | The app keeps the engine locked until consent is answered; an app-launched engine with no record denies everything. |
| 11 | `cancel.py`, `orchestrator.py` | "Stop" cut the audio but **nothing checked the cancellation token** — the model's actions still ran — and a turn queued for the lock could steal the running turn's slot. | Token checked before every skill, lock before slot, `Cancelled` handled; streams closed by cancel hooks. |
| 12 | `stt/tiered.py` | Fast-pass confidence on real speech averaged ~0.3 against a 0.62 threshold, so **92 % of utterances were decoded twice** (5–9 s extra), confirmation answers included. | Route-gated escalation (§5.5); confirmations decode once when clear. |
| 13 | `orchestrator.py` | A command typed in the HUD was confirmed by listening on a server thread while the listen loop read the same capture queue — **two readers split the answer**, and with the microphone closed every gated command was refused. | HUD turns confirm on screen and never read the microphone. |
| 14 | `skills/knowledge.py` | `answer_question` / `translate_text` were model tools whose bodies asked the model again — **two calls per question**. | Hidden from the tool list. |
| 15 | `tts/edge.py` | edge-tts 7.2.8 was being refused (HTTP 403) and a failed synthesis meant **a silent reply**. | `edge-tts>=7.3.1`; SAPI speaks whatever Edge couldn't. |
| 16 | `tts/sapi.py` | The SAPI voice was a COM object created on one thread and used from others. | One voice per thread; `stop()` purges. |
| 17 | `audio/player.py` | A new output stream per sentence (gaps, a device reopen each time) and a start stamp taken at stream open rather than at sound. | One low-latency session per reply; first-audio stamp. |
