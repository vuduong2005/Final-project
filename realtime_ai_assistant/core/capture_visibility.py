"""Maria's own windows in screen captures.

The player's screenshots (Print Screen, recordings, screen sharing) should show her chat box, status
window and avatar. Her OWN pictures of the game must not. Normally she asks Windows for the game
window's content only, so her windows cannot be in it. When she has to copy the screen itself (some
fullscreen modes, or CAPTURE_ONLY_GAME off), `hidden_for_grab()` takes her windows out of captures
for that moment. Windows refuses to change this for some see-through windows (her avatar: error 8),
so those are painted out of her copy instead.

Each of her windows is handed to `register()`.
"""
import contextlib
import ctypes
import logging
import sys
import threading
from ctypes import wintypes
from typing import Dict, List

log = logging.getLogger("AssistantLogger")

SHOW_IN_SCREENSHOTS = True          # False: her windows never appear in the player's screenshots

WDA_NONE = 0x0
WDA_EXCLUDEFROMCAPTURE = 0x11       # Windows 10 version 2004 or newer

_lock = threading.Lock()            # also held during a grab, so two grabs cannot undo each other
_windows: Dict[int, bool] = {}      # window handle -> may the player's screenshots show it?

_user32 = _dwm = None
if sys.platform == "win32":
    try:
        _user32 = ctypes.WinDLL("user32", use_last_error=True)
        _user32.SetWindowDisplayAffinity.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        _user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        for _name in ("IsWindow", "IsWindowVisible"):
            getattr(_user32, _name).argtypes = [wintypes.HANDLE]
            getattr(_user32, _name).restype = wintypes.BOOL
        _user32.GetWindowRect.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.RECT)]
        _user32.GetWindowRect.restype = wintypes.BOOL
        _dwm = ctypes.WinDLL("dwmapi")
    except (OSError, AttributeError) as e:
        log.warning(f"Screen capture settings for Maria's windows are not available: {e}")


def _apply(hwnd: int, visible: bool) -> bool:
    return bool(_user32.SetWindowDisplayAffinity(hwnd, WDA_NONE if visible else WDA_EXCLUDEFROMCAPTURE))


def register(hwnd: int, show: bool = None) -> bool:
    """One of Maria's windows. `show` (default SHOW_IN_SCREENSHOTS): visible in the player's
    screenshots. Returns False when Windows would not set it."""
    if _user32 is None or not hwnd:
        return False
    show = SHOW_IN_SCREENSHOTS if show is None else show
    with _lock:
        _windows[hwnd] = show
        return _apply(hwnd, show)


def reapply(hwnd: int) -> bool:
    """Call after showing a window: Windows can drop the setting when a window is hidden or shown, so
    one that must stay out of screenshots would quietly appear in them. Keeps what register() was
    told; a window it has not seen (Tk rebuilt it) is registered."""
    with _lock:
        show = _windows.get(hwnd)
    return register(hwnd, show)


class _Grab:
    """What the code copying the screen must still do: paint out the windows that stayed in it."""

    def __init__(self, stayed: List[int]):
        self.stayed = stayed

    def paint_out(self, image, left: int, top: int):
        """`image` is the copy of the screen area starting at (left, top). Returns it with those
        windows painted black."""
        for hwnd in self.stayed:
            rect = wintypes.RECT()
            if not _user32.IsWindowVisible(hwnd) or not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                continue
            box = (max(0, rect.left - left), max(0, rect.top - top),
                   min(image.width, rect.right - left), min(image.height, rect.bottom - top))
            if box[2] > box[0] and box[3] > box[1]:
                image.paste((0, 0, 0), box)
        return image


@contextlib.contextmanager
def hidden_for_grab():
    """Around a copy of the screen: none of Maria's windows is in it, as long as the picture is passed
    through the returned object's `paint_out()`."""
    if _user32 is None:
        yield _Grab([])
        return
    with _lock:
        shown = [hwnd for hwnd, show in _windows.items() if show]
        hidden, stayed = [], []
        for hwnd in shown:
            if _apply(hwnd, False):
                hidden.append(hwnd)
            elif _user32.IsWindow(hwnd):
                stayed.append(hwnd)                  # Windows refused: paint it out
            else:
                _windows.pop(hwnd, None)            # the window is gone
        if hidden and _dwm is not None:
            _dwm.DwmFlush()                          # wait until the screen has been redrawn without them
        try:
            yield _Grab(stayed)
        finally:
            for hwnd in hidden:
                _apply(hwnd, True)
