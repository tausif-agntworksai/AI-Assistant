"""Seeing the screen for "look at my screen" — one window, on request, in memory.

Three decisions make this safe enough to offer at all:

* **Which window.** The one the user is looking at — the topmost real window —
  but never Jarvis's own. A question typed into the HUD makes the HUD the
  foreground window, and a picture of the question is no use to anyone, so
  windows owned by the desktop app's process are skipped.
* **Only that window.** `PrintWindow` asks the window to render itself, so
  whatever overlaps it (the always-on-top HUD, a notification) is not in the
  picture. A region grab of the screen is the fallback when a window can't
  render itself (some GPU-composited apps return black).
* **Never on disk.** The picture is encoded in memory and handed to the
  request; nothing here writes a file.
"""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

#: Longest edge sent to a model. Larger images cost more and are scaled down
#: by the provider anyway.
MAX_EDGE = 1568

_PW_RENDERFULLCONTENT = 2
_DWMWA_CLOAKED = 14
_WS_EX_TOOLWINDOW = 0x00000080
_GWL_EXSTYLE = -20
#: DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 — real pixels on scaled displays.
_PER_MONITOR_V2 = ctypes.c_void_p(-4)


class _DpiAware:
    """Per-monitor DPI awareness for this thread only, restored on exit.

    Without it a DPI-unaware process gets virtualised window sizes on a scaled
    display, and the capture comes back cropped or blurred.
    """

    def __enter__(self) -> "_DpiAware":
        self._previous = None
        try:
            set_context = ctypes.windll.user32.SetThreadDpiAwarenessContext
            # A handle, not an int: the default return type would truncate it
            # on 64-bit Windows and the restore below would set garbage.
            set_context.restype = ctypes.c_void_p
            set_context.argtypes = [ctypes.c_void_p]
            self._previous = set_context(_PER_MONITOR_V2)
        except (AttributeError, OSError):
            pass
        return self

    def __exit__(self, *exc: object) -> None:
        if self._previous:
            try:
                ctypes.windll.user32.SetThreadDpiAwarenessContext(self._previous)
            except (AttributeError, OSError):
                pass


def _excluded_pids() -> set[int]:
    """This engine, and the desktop app that started it (whose window is the HUD)."""
    return {os.getpid(), os.getppid()}


def _is_cloaked(hwnd: int) -> bool:
    """Windows 10+ hides suspended Store apps by cloaking, not by hiding them."""
    try:
        cloaked = ctypes.c_int(0)
        ctypes.windll.dwmapi.DwmGetWindowAttribute(
            ctypes.c_void_p(hwnd), _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        return bool(cloaked.value)
    except (AttributeError, OSError):
        return False


def target_window(excluded: set[int] | None = None) -> dict[str, Any] | None:
    """The topmost visible, titled, unminimised window not belonging to Jarvis.

    `EnumWindows` walks top-level windows in z-order, top first, so the first
    one that qualifies is what the user is looking at.
    """
    try:
        import win32gui
        import win32process
    except ImportError:
        return None

    excluded = _excluded_pids() if excluded is None else excluded
    found: dict[str, Any] = {}

    def visit(hwnd: int, _: Any) -> bool:
        if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd).strip()
        if not title or title == "Program Manager":
            return True
        if win32gui.GetWindowLong(hwnd, _GWL_EXSTYLE) & _WS_EX_TOOLWINDOW or _is_cloaked(hwnd):
            return True
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        if right - left < 50 or bottom - top < 50:
            return True
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        if pid in excluded:
            return True
        found.update(hwnd=hwnd, title=title, pid=pid)
        return False  # stop at the first match

    with _DpiAware():
        try:
            win32gui.EnumWindows(visit, None)
        except Exception as exc:  # noqa: BLE001 - EnumWindows raises when visit returns False
            if not found:
                log.debug("Could not enumerate windows: %s", exc)
    return found or None


def capture_window(hwnd: int) -> np.ndarray | None:
    """The window's own pixels as an (h, w, 3) BGR array, or None."""
    with _DpiAware():
        image = _print_window(hwnd)
        if image is None or not image.any():
            image = _grab_region(hwnd)
    return image


def _print_window(hwnd: int) -> np.ndarray | None:
    try:
        import win32gui
        import win32ui
    except ImportError:
        return None

    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return None
    window_dc = win32gui.GetWindowDC(hwnd)
    source = win32ui.CreateDCFromHandle(window_dc)
    memory_dc = source.CreateCompatibleDC()
    bitmap = win32ui.CreateBitmap()
    try:
        bitmap.CreateCompatibleBitmap(source, width, height)
        memory_dc.SelectObject(bitmap)
        # pywin32's win32gui has no PrintWindow; user32 does.
        if not ctypes.windll.user32.PrintWindow(hwnd, memory_dc.GetSafeHdc(), _PW_RENDERFULLCONTENT):
            return None
        pixels = np.frombuffer(bitmap.GetBitmapBits(True), dtype=np.uint8)
        return pixels.reshape(height, width, 4)[:, :, :3].copy()
    except Exception as exc:  # noqa: BLE001
        log.debug("PrintWindow failed: %s", exc)
        return None
    finally:
        win32gui.DeleteObject(bitmap.GetHandle())
        memory_dc.DeleteDC()
        source.DeleteDC()
        win32gui.ReleaseDC(hwnd, window_dc)


def _grab_region(hwnd: int) -> np.ndarray | None:
    try:
        import mss
        import win32gui

        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        with mss.mss() as sct:
            shot = sct.grab({"left": left, "top": top,
                             "width": right - left, "height": bottom - top})
        return np.asarray(shot)[:, :, :3].copy()
    except Exception as exc:  # noqa: BLE001
        log.debug("Region grab failed: %s", exc)
        return None


def capture_screen() -> np.ndarray | None:
    """Every monitor, as one (h, w, 3) BGR array."""
    try:
        import mss

        with mss.mss() as sct:
            shot = sct.grab(sct.monitors[0])
        return np.asarray(shot)[:, :, :3].copy()
    except Exception as exc:  # noqa: BLE001
        log.debug("Screen grab failed: %s", exc)
        return None


def encode(image: np.ndarray, max_edge: int = MAX_EDGE) -> tuple[bytes, str]:
    """Scale to at most `max_edge` and encode in memory. Returns (bytes, mime)."""
    height, width = image.shape[:2]
    scale = min(1.0, max_edge / max(height, width))
    try:
        import cv2

        if scale < 1.0:
            image = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))),
                               interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            return buffer.tobytes(), "image/jpeg"
    except ImportError:
        pass

    # No OpenCV: a plain stride downscale and mss's own PNG writer.
    import mss.tools

    step = max(1, int(np.ceil(1.0 / scale))) if scale < 1.0 else 1
    small = np.ascontiguousarray(image[::step, ::step, ::-1])  # BGR -> RGB
    png = mss.tools.to_png(small.tobytes(), (small.shape[1], small.shape[0]))
    return png, "image/png"
