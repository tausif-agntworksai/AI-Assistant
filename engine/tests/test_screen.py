# -*- coding: utf-8 -*-
"""Which window "look at my screen" looks at, and how the picture is packed.

The HUD is the foreground window whenever the question was typed into it, so
choosing "the foreground window" would send a picture of the question. These
tests walk a fake z-order and check the HUD — and anything hidden, minimised,
tool-sized or cloaked — is passed over.
"""

import sys
import types

import numpy as np
import pytest

from jarvis import screen

HUD_PID = 4242


class _Win:
    def __init__(self, hwnd, title, pid, visible=True, iconic=False, size=(800, 600),
                 tool=False):
        self.hwnd, self.title, self.pid = hwnd, title, pid
        self.visible, self.iconic, self.size, self.tool = visible, iconic, size, tool


def _fake_desktop(monkeypatch, windows):
    by_handle = {w.hwnd: w for w in windows}

    def enum_windows(callback, extra):
        for w in windows:  # top of the z-order first
            if callback(w.hwnd, extra) is False:
                raise RuntimeError("EnumWindows stopped by the callback")

    win32gui = types.SimpleNamespace(
        EnumWindows=enum_windows,
        IsWindowVisible=lambda h: by_handle[h].visible,
        IsIconic=lambda h: by_handle[h].iconic,
        GetWindowText=lambda h: by_handle[h].title,
        GetWindowLong=lambda h, index: screen._WS_EX_TOOLWINDOW if by_handle[h].tool else 0,
        GetWindowRect=lambda h: (0, 0, *by_handle[h].size),
    )
    win32process = types.SimpleNamespace(
        GetWindowThreadProcessId=lambda h: (1, by_handle[h].pid))
    monkeypatch.setitem(sys.modules, "win32gui", win32gui)
    monkeypatch.setitem(sys.modules, "win32process", win32process)
    monkeypatch.setattr(screen, "_is_cloaked", lambda h: False)


def test_the_hud_is_never_the_window_looked_at(monkeypatch):
    _fake_desktop(monkeypatch, [
        _Win(1, "Jarvis", HUD_PID),
        _Win(2, "Visual Studio Code", 100),
    ])
    found = screen.target_window(excluded={HUD_PID})
    assert found and found["title"] == "Visual Studio Code"


def test_hidden_minimised_tool_and_tiny_windows_are_passed_over(monkeypatch):
    _fake_desktop(monkeypatch, [
        _Win(1, "Hidden", 1, visible=False),
        _Win(2, "Minimised", 2, iconic=True),
        _Win(3, "Floating toolbar", 3, tool=True),
        _Win(4, "Tray popup", 4, size=(20, 20)),
        _Win(5, "", 5),
        _Win(6, "Program Manager", 6),
        _Win(7, "Error - Event Viewer", 7),
    ])
    found = screen.target_window(excluded=set())
    assert found and found["title"] == "Error - Event Viewer"


def test_nothing_to_look_at_is_none(monkeypatch):
    _fake_desktop(monkeypatch, [_Win(1, "Jarvis", HUD_PID)])
    assert screen.target_window(excluded={HUD_PID}) is None


def test_a_big_capture_is_scaled_down_and_encoded_in_memory():
    pytest.importorskip("cv2")
    image = np.full((2160, 3840, 3), 128, dtype=np.uint8)
    data, mime = screen.encode(image)
    assert mime == "image/jpeg" and data[:2] == b"\xff\xd8"
    import cv2

    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) <= screen.MAX_EDGE


def test_without_opencv_it_still_encodes(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)  # import cv2 -> ImportError
    image = np.full((400, 600, 3), 200, dtype=np.uint8)
    data, mime = screen.encode(image, max_edge=300)
    assert mime == "image/png" and data[:8] == b"\x89PNG\r\n\x1a\n"
