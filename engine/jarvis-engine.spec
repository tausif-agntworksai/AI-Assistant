# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Jarvis engine.

One-folder, not one-file: onnxruntime and ctranslate2 ship native DLLs that a
one-file build unpacks to a temp directory on every launch, which is slow and
a common source of load failures. The folder is bundled into the installer as
an extraResource, so the user never sees it.
"""

from PyInstaller.utils.hooks import collect_all

# These carry native libraries and/or on-disk model assets that PyInstaller's
# default analysis misses, so pull each one in wholesale.
BUNDLE = (
    "openwakeword",       # bundled melspectrogram / embedding ONNX graphs
    "faster_whisper",     # assets + tokenizer data
    "onnxruntime",        # native inference DLLs
    "ctranslate2",        # native Whisper runtime
    "av",                 # audio decoding
    "edge_tts",
    "sounddevice",        # bundles the PortAudio DLL
    "indic_transliteration",
    "pycaw",
    "comtypes",
    "anthropic",
)

datas, binaries, hiddenimports = [], [], []
for package in BUNDLE:
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

# Every skill module is imported by name at runtime, so static analysis can't
# see them. Listed from the directory rather than by hand: a hand-kept list
# here silently dropped `camera` and `calls` from the installed app, and
# `--doctor` (run on the frozen build by build-engine.ps1) now fails if any
# module in `jarvis.skills._MODULES` cannot be imported.
from pathlib import Path

hiddenimports += [
    f"jarvis.skills.{path.stem}"
    for path in sorted((Path(SPECPATH) / "jarvis" / "skills").glob("*.py"))
    if path.stem != "__init__"
]
# The model providers are built inside `_build_registry()` rather than imported
# at module scope, so static analysis misses them too. Without these the frozen
# build starts fine and then fails on the first question with
# "No module named jarvis.llm.anthropic_provider".
hiddenimports += [
    f"jarvis.llm.{name}"
    for name in ("base", "anthropic_provider", "gemini_provider", "openai_compatible")
]

# Speech backends, same reason: chosen at runtime from config or a pushed key.
hiddenimports += [
    "jarvis.stt.local_whisper", "jarvis.stt.cloud", "jarvis.stt.tiered",
    "jarvis.stt.selection", "jarvis.tts.edge", "jarvis.tts.sapi",
]

# Diagnostics, imported inside their own command handlers so that starting the
# assistant does not pay for them. PyInstaller only follows imports it can see,
# so a lazily-imported diagnostic goes missing from the frozen build — and it
# goes missing exactly when someone is already trying to work out why the
# microphone is not behaving.
hiddenimports += ["jarvis.audio.wake_tune"]

# Imported inside the functions that use them — so a missing piece costs one
# feature rather than the start-up — and so, like the diagnostics above, out
# of PyInstaller's sight: memory and screen vision with their encryption and
# window capture, the streamed model reply, the hearing policy, the turn
# detector and the evaluation harness.
hiddenimports += [
    "jarvis.memory", "jarvis.screen", "jarvis.llm.streaming", "jarvis.stt.policy",
    "jarvis.audio.turn", "jarvis.evaluate", "win32crypt", "win32ui", "mss", "mss.tools",
]

# OpenCV is imported inside `take_photo` so that a machine without it loses one
# skill rather than failing to start. PyInstaller cannot see that import, and
# `cv2` needs its binaries collected rather than just its module named.
try:
    _cv2_datas, _cv2_binaries, _cv2_hidden = collect_all("cv2")
    datas += _cv2_datas
    binaries += _cv2_binaries
    hiddenimports += _cv2_hidden
except Exception:  # noqa: BLE001 - not installed; take_photo says so at runtime
    pass

hiddenimports += [
    "win32com.client", "pythoncom", "pywintypes", "win32gui", "win32process",
    "win32api", "win32con", "wmi", "uvicorn.logging", "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto", "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
]

datas += [("config.example.yaml", "."), (".env.example", ".")]

a = Analysis(
    ["run_engine.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "pandas", "scipy.spatial.cKDTree", "PyQt5", "PySide6"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="jarvis-engine",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,          # UPX corrupts some ONNX runtime DLLs
    console=True,       # the desktop app captures stdout for its log view
    disable_windowed_traceback=False,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="jarvis-engine",
)
