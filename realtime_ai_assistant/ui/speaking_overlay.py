r"""Maria on top of the game: a small pixel-art portrait in a corner of the screen.

While she is silent she waits, dimmed, and blinks. While she talks she smiles with her eyes
closed and her mouth follows her voice. When a line sounds sad, stunned, excited, annoyed or
shy (core/emotion.py decides), she shows that face instead, its mouth also following her voice.
The glow around her takes the mood's colour (green while talking, blue when sad, ...). For a
danger warning she looks alarmed, shakes a little and gets a red outline. The pictures come
from ui/maria_sprite.py.

The window is click-through (the mouse goes straight to Minecraft), never takes keyboard
focus, and is hidden from screen capture, so it never shows up in the screenshots that go
to the detectors. Windows only; on other systems it simply does nothing.

Try it without the game (run from the realtime_ai_assistant folder):
    venv\Scripts\python.exe ui\speaking_overlay.py
"""
import ctypes
import os
import random
import sys
import threading
import time
import tkinter as tk
from ctypes import wintypes

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import capture_visibility, speech_state
from ui import maria_sprite
from utils.logger import get_logger

logger = get_logger()

# ---- Edit these to taste ----------------------------------------------------
# Her size and spot are settings (OVERLAY_SIZE, OVERLAY_X, OVERLAY_Y in core/settings.py), changed
# with "Move Maria" in the Status window. The values here are used when no setting is saved.
OVERLAY_ENABLED = True
OVERLAY_SIZE = 128                  # rough size in pixels; snapped so every block is a whole number of pixels
OVERLAY_POSITION = "bottom-right"   # where she starts: top-left, top-right, bottom-left or bottom-right
OVERLAY_MARGIN = 24                 # gap to the screen edge
SHOW_WHEN_IDLE = True               # False: she only appears while speaking
IDLE_OPACITY = 0.6                  # how solid she is while silent (1.0 = fully solid)
HIDE_FROM_CAPTURE = True            # keep her out of the screenshots sent to the detectors
# ------------------------------------------------------------------------------


def compose(sprite: Image.Image, block: int, mood: str = "idle", level: float = 0.0,
            speaking: bool = False, shake: int = 0, body: Image.Image = None) -> Image.Image:
    """One finished window picture: the sprite frame, with its glow while speaking, enlarged so
    each block is `block` pixels, lifted a little with the voice and nudged sideways by `shake`.
    `body` (her idle frame) makes the glow follow only her outline, not marks drawn around her."""
    if speaking:
        sprite = maria_sprite.with_glow(sprite, mood, level, outline_of=body)
    size = sprite.width * block
    big = sprite.resize((size, size), Image.NEAREST)
    lift = round(level * block * 0.75) if speaking else 0
    if not lift and not shake:
        return big
    moved = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    moved.paste(big, (shake, -lift))
    return moved


def with_move_frame(image: Image.Image) -> Image.Image:
    """Her picture while she is being moved: a faint backdrop over the whole square (so every
    pixel of it can be grabbed with the mouse) and a dashed white-and-black border around it."""
    size = image.width
    framed = Image.new("RGBA", image.size, (255, 255, 255, 60))
    framed.alpha_composite(image)
    dash = max(4, size // 16)
    for i in range(size):
        colour = (255, 255, 255, 255) if (i // dash) % 2 == 0 else (0, 0, 0, 255)
        for t in range(2):                                           # a border two pixels thick
            for x, y in ((i, t), (i, size - 1 - t), (t, i), (size - 1 - t, i)):
                framed.putpixel((x, y), colour)
    return framed


_unsaved = {}                 # her place when the settings cannot load (the demo without a .env): kept until exit


def _setting(key: str, default):
    """A saved setting, or what was set this run / `default` when the settings cannot load."""
    try:
        from core import settings
        return settings.get(key)
    except Exception:
        return _unsaved.get(key, default)


def _save_settings(**values):
    try:
        from core import settings
        for key, value in values.items():
            settings.update(key, value)
    except Exception as e:
        _unsaved.update(values)
        logger.warning(f"Maria's place on screen is kept only until the app closes: {e}")


def placement(saved_x: int, saved_y: int, wanted_size: int, scale: float, screen: tuple, desktop: tuple,
              margin: int = OVERLAY_MARGIN, corner: str = OVERLAY_POSITION) -> tuple:
    """Where she goes and how big: (x, y, block, size) in screen pixels.

    `wanted_size` and the saved spot (saved_x, saved_y) are in pixels before Windows scaling
    (`scale`, e.g. 1.5 at 150%), so they mean the same place whether or not the app has switched
    to real screen pixels yet. Her size is snapped so every block of her art is a whole number of
    pixels. `screen` is the main screen (width, height) and `desktop` the whole desktop over all
    screens (left, top, width, height), both in real pixels. The saved spot is used when her
    middle is still on the desktop; otherwise (nothing saved, or the screen it was on is gone)
    she goes to her corner of the main screen."""
    block = max(1, round(wanted_size * scale / maria_sprite.CELLS))
    size = block * maria_sprite.CELLS
    x, y = round(saved_x * scale), round(saved_y * scale)
    left, top, width, height = desktop
    middle_x, middle_y = x + size // 2, y + size // 2
    if (saved_x, saved_y) != (-1, -1) and left <= middle_x < left + width and top <= middle_y < top + height:
        return x, y, block, size
    gap = round(margin * scale)
    x = gap if "left" in corner else screen[0] - size - gap
    y = gap if "top" in corner else screen[1] - size - gap
    return x, y, block, size


def resized(x: int, y: int, size: int, steps: int, scale: float) -> tuple:
    """One scroll over her (x, y, size in real pixels): `steps` blocks bigger, or smaller when
    negative, keeping her middle in place. Returns the settings to save, in pixels before
    Windows scaling: (OVERLAY_X, OVERLAY_Y, OVERLAY_SIZE)."""
    block = size // maria_sprite.CELLS
    smallest = max(1, round(64 * scale / maria_sprite.CELLS))
    largest = max(smallest, int(640 * scale / maria_sprite.CELLS))
    new_block = max(smallest, min(largest, block + steps))
    new_size = new_block * maria_sprite.CELLS
    shift = (new_size - size) // 2
    return (round((x - shift) / scale), round((y - shift) / scale),
            max(64, min(640, round(new_size / scale))))


# ============================================================================
# THE WINDOW (Windows only: a layered window with real per-pixel transparency)
# ============================================================================

_GA_ROOT = 2
_GWL_EXSTYLE = -20
_WS_EX_TOPMOST, _WS_EX_TRANSPARENT, _WS_EX_TOOLWINDOW = 0x8, 0x20, 0x80
_WS_EX_LAYERED, _WS_EX_NOACTIVATE = 0x80000, 0x08000000
_WDA_EXCLUDEFROMCAPTURE = 0x11
_ULW_ALPHA = 2
_SWP_NOSIZE, _SWP_NOMOVE, _SWP_NOACTIVATE = 0x1, 0x2, 0x10
_HWND_TOPMOST = -1


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


def _win_api():
    """user32 and gdi32 with the argument types spelled out (handles are 64-bit)."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    H, P = wintypes.HANDLE, ctypes.c_void_p
    user32.GetAncestor.argtypes, user32.GetAncestor.restype = [H, wintypes.UINT], H
    user32.GetWindowLongW.argtypes, user32.GetWindowLongW.restype = [H, ctypes.c_int], wintypes.LONG
    user32.SetWindowLongW.argtypes, user32.SetWindowLongW.restype = [H, ctypes.c_int, wintypes.LONG], wintypes.LONG
    user32.SetWindowDisplayAffinity.argtypes, user32.SetWindowDisplayAffinity.restype = [H, wintypes.DWORD], wintypes.BOOL
    user32.SetWindowPos.argtypes = [H, H, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.GetSystemMetrics.argtypes, user32.GetSystemMetrics.restype = [ctypes.c_int], ctypes.c_int
    user32.GetCursorPos.argtypes, user32.GetCursorPos.restype = [ctypes.POINTER(wintypes.POINT)], wintypes.BOOL
    user32.GetDC.argtypes, user32.GetDC.restype = [H], H
    user32.ReleaseDC.argtypes, user32.ReleaseDC.restype = [H, H], ctypes.c_int
    user32.UpdateLayeredWindow.argtypes = [H, H, P, P, H, P, wintypes.DWORD, P, wintypes.DWORD]
    user32.UpdateLayeredWindow.restype = wintypes.BOOL
    gdi32.CreateCompatibleDC.argtypes, gdi32.CreateCompatibleDC.restype = [H], H
    gdi32.CreateDIBSection.argtypes = [H, P, wintypes.UINT, ctypes.POINTER(P), H, wintypes.DWORD]
    gdi32.CreateDIBSection.restype = H
    gdi32.SelectObject.argtypes, gdi32.SelectObject.restype = [H, H], H
    gdi32.DeleteObject.argtypes, gdi32.DeleteObject.restype = [H], wintypes.BOOL
    gdi32.DeleteDC.argtypes, gdi32.DeleteDC.restype = [H], wintypes.BOOL
    return user32, gdi32


def _to_premultiplied_bgra(image: Image.Image) -> bytes:
    """Windows wants BGRA with the colours already multiplied by the alpha."""
    red, green, blue, alpha = image.convert("RGBa").split()
    return Image.merge("RGBA", (blue, green, red, alpha)).tobytes()


_instance = None              # the overlay, once made (for the Move Maria buttons in the Status window)
_move_listeners = []          # callback(moving: bool) when move mode is switched on or off


def move_mode_on() -> bool:
    """Is she being moved right now (clickable, with a dashed frame)?"""
    return bool(_instance is not None and _instance.active and _instance.moving)


def toggle_move_mode() -> bool:
    """Switch move mode on or off; returns whether it is on now. Call on the Tk thread."""
    if _instance is None or not _instance.active:
        return False
    return _instance.set_move_mode(not _instance.moving)


def reset_place():
    """Back to her starting corner and size. Call on the Tk thread."""
    if _instance is not None:
        _instance._drag = None                          # a drag going on now must not undo the reset when let go
    _unsaved.clear()
    try:
        from core import settings
        for key in ("OVERLAY_X", "OVERLAY_Y", "OVERLAY_SIZE"):
            settings.reset(key)
    except Exception as e:
        logger.warning(f"Could not reset Maria's saved place on screen: {e}")
    if _instance is not None and _instance.active:
        _instance._place()


def on_move_mode_change(callback):
    _move_listeners.append(callback)


class SpeakingOverlay:
    """Create once, after the main Tk window exists. It then animates itself.

    Move mode (toggle_move_mode): she stops being click-through and gets a dashed frame. Drag her
    with the left mouse button, scroll over her to make her bigger or smaller, right-click her (or
    press the button again) to finish. Her spot and size are saved as settings."""

    def __init__(self, root: tk.Misc, hide_from_capture: bool = HIDE_FROM_CAPTURE):
        global _instance
        self.active = False
        self.moving = False
        self._drag = None                               # (cursor x, cursor y, window x, window y) while dragging
        self._scale = 1.0
        self._failures = 0                              # frames that could not be drawn (see _tick)
        if not OVERLAY_ENABLED or sys.platform != "win32":
            return
        try:
            self._user32, self._gdi32 = _win_api()
            self.block = max(1, round(OVERLAY_SIZE / maria_sprite.CELLS))
            self.size = self.block * maria_sprite.CELLS
            self.window = tk.Toplevel(root)
            self.window.overrideredirect(True)
            self.window.attributes("-topmost", True)
            self.window.geometry(f"{self.size}x{self.size}+0+0")   # _place() moves it to its corner
            self.window.update_idletasks()

            self.hwnd = self._user32.GetAncestor(self.window.winfo_id(), _GA_ROOT)
            style = self._user32.GetWindowLongW(self.hwnd, _GWL_EXSTYLE)
            style |= _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE | _WS_EX_TOOLWINDOW | _WS_EX_TOPMOST
            self._user32.SetWindowLongW(self.hwnd, _GWL_EXSTYLE, style)
            # hide_from_capture: keep her out of the pictures sent to the detectors. The player's own
            # screenshots still show her (core/capture_visibility.py).
            if hide_from_capture and not capture_visibility.register(self.hwnd):
                logger.warning("Speaking overlay: could not set how it appears in screen captures "
                               "(needs Windows 10 version 2004 or newer).")

            self._frames = None                     # filled in by a helper thread (takes a second or two)
            threading.Thread(target=self._draw_frames, daemon=True, name="OverlayFrames").start()
            self._shown = 0.0                       # the smoothed mouth opening
            self._opacity = IDLE_OPACITY if SHOW_WHEN_IDLE else 0.0
            self._blink_until = 0.0
            self._next_blink = time.monotonic() + random.uniform(2.5, 5.0)
            self._last_frame = None
            self._last_place = 0.0
            self._placed = None
            for event, handler in (("<ButtonPress-1>", self._on_press), ("<B1-Motion>", self._on_drag),
                                   ("<ButtonRelease-1>", self._on_release), ("<MouseWheel>", self._on_wheel),
                                   ("<ButtonPress-3>", lambda _event: self.set_move_mode(False))):
                self.window.bind(event, handler)
            self.active = True
            _instance = self
            self._place()
            self._tick()
            logger.info("🙂 Speaking overlay ready")
        except Exception as e:
            logger.error(f"Speaking overlay could not start: {e}", exc_info=True)

    def _draw_frames(self):
        try:
            self._frames = maria_sprite.build_frames()
        except Exception as e:
            logger.error(f"Speaking overlay could not draw Maria: {e}", exc_info=True)

    # ------------------------------------------------------------------
    def _place(self):
        """Put the window at her saved spot and size (or her corner), on top of everything.

        Repeated every half second for three reasons. A fullscreen game can cover it. A changed
        setting (size, spot) shows up. And the screen-capture library switches the whole app to
        real screen pixels on its first screenshot (on a display scaled to 150%, the screen goes
        from 1707 to 2560 wide for us), which would leave her small and away from her spot unless
        she is placed again.
        """
        user32 = self._user32
        try:
            scale = user32.GetDpiForSystem() / 96      # 1.0 while Windows still scales us itself
        except AttributeError:                          # Windows older than 10 (1607)
            scale = 1.0
        if self._drag is not None and scale != self._scale:
            # Windows switched pixel sizes in the middle of a drag (the first screenshot does that): the drag's
            # numbers are in the old pixels, so drop it instead of saving a wrong spot. She goes back to her
            # saved spot; the player can simply drag again.
            self._drag = None
        self._scale = scale
        if self._drag is not None:                      # being dragged: the mouse decides where she is
            user32.SetWindowPos(self.hwnd, _HWND_TOPMOST, 0, 0, 0, 0, _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE)
            return
        screen = (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
        desktop = tuple(user32.GetSystemMetrics(i) for i in (76, 77, 78, 79))   # every screen together
        x, y, block, size = placement(_setting("OVERLAY_X", -1), _setting("OVERLAY_Y", -1),
                                      _setting("OVERLAY_SIZE", OVERLAY_SIZE), scale, screen, desktop)
        if (x, y, size) != self._placed:
            self._placed = (x, y, size)
            self.block, self.size = block, size
            self._last_frame = None                     # draw again at the new size
            user32.SetWindowPos(self.hwnd, _HWND_TOPMOST, x, y, size, size, _SWP_NOACTIVATE)
        else:
            user32.SetWindowPos(self.hwnd, _HWND_TOPMOST, 0, 0, 0, 0,
                                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE)

    # ------------------------------------------------------------------ moving and resizing her
    def set_move_mode(self, on: bool) -> bool:
        """On: she takes the mouse (no longer click-through) and shows a dashed frame. Off: the
        mouse goes straight through her to the game again."""
        if not self.active or on == self.moving:
            return self.moving
        if not on and self._drag is not None:
            self._on_release(None)                      # finished in the middle of a drag: keep where she was put
        style = self._user32.GetWindowLongW(self.hwnd, _GWL_EXSTYLE)
        style = style & ~_WS_EX_TRANSPARENT if on else style | _WS_EX_TRANSPARENT
        self._user32.SetWindowLongW(self.hwnd, _GWL_EXSTYLE, style)
        self.moving, self._drag, self._last_frame = on, None, None
        logger.info("🖱️  Move Maria: " + ("on (drag her, scroll to resize, right-click to finish)" if on else "off"))
        for callback in list(_move_listeners):
            try:
                callback(on)
            except Exception as e:
                logger.error(f"Move-mode listener failed: {e}", exc_info=True)
        return on

    def _cursor(self):
        """The mouse position in the same pixels as the window position."""
        point = wintypes.POINT()
        self._user32.GetCursorPos(ctypes.byref(point))
        return point.x, point.y

    def _on_press(self, _event):
        if self.moving and self._placed:
            self._drag = self._cursor() + tuple(self._placed[:2])

    def _on_drag(self, _event):
        if self._drag is None:
            return
        cursor_x, cursor_y = self._cursor()
        start_x, start_y, window_x, window_y = self._drag
        x, y = window_x + cursor_x - start_x, window_y + cursor_y - start_y
        self._user32.SetWindowPos(self.hwnd, _HWND_TOPMOST, x, y, 0, 0, _SWP_NOSIZE | _SWP_NOACTIVATE)
        self._placed = (x, y, self._placed[2])

    def _on_release(self, _event):
        if self._drag is None:
            return
        self._on_drag(None)                             # the last movement can come after the button is let go
        self._drag = None
        x, y, _ = self._placed
        _save_settings(OVERLAY_X=round(x / self._scale), OVERLAY_Y=round(y / self._scale))

    def _on_wheel(self, event):
        if not self.moving or self._drag is not None or not self._placed:
            return
        x, y, size = self._placed
        new_x, new_y, new_size = resized(x, y, size, 1 if event.delta > 0 else -1, self._scale)
        _save_settings(OVERLAY_X=new_x, OVERLAY_Y=new_y, OVERLAY_SIZE=new_size)
        self._place()

    # ------------------------------------------------------------------
    def _tick(self):
        if not self.active:
            return
        try:
            now = time.monotonic()
            if now - self._last_place > 0.5:
                self._last_place = now
                self._place()
            level = speech_state.level()
            speaking = level is not None
            mood = (speech_state.mood() or "talk") if speaking else "idle"
            target = level or 0.0
            # open fast, close a little slower: reads as speech instead of flicker
            self._shown += (target - self._shown) * (0.6 if target > self._shown else 0.35)
            want = 1.0 if speaking or self.moving else (IDLE_OPACITY if SHOW_WHEN_IDLE else 0.0)
            self._opacity += (want - self._opacity) * 0.3

            if now >= self._next_blink:
                self._blink_until = now + 0.13
                self._next_blink = now + random.uniform(2.5, 5.0)
            blink = now < self._blink_until
            shake = random.choice((-1, 0, 1)) * self.block if mood == "alarm" else 0

            if self._frames is not None:
                key = maria_sprite.frame_key(mood, self._shown, blink, self._frames)
                frame = (key, round(self._shown * 8) if speaking else 0, shake, self.block,
                         round(self._opacity * 40), self.moving)
                if frame != self._last_frame:
                    self._last_frame = frame
                    picture = compose(self._frames[key], self.block, mood, self._shown, speaking, shake,
                                      body=self._frames[("idle", False)])
                    self._push(with_move_frame(picture) if self.moving else picture, self._opacity)

            busy = speaking or self._shown > 0.02 or abs(want - self._opacity) > 0.02 or blink or self.moving
            self.window.after(33 if busy or self._frames is None else 120, self._tick)
        except tk.TclError:
            self.active = False                     # the app is closing
        except Exception as e:
            # One bad frame must not end the overlay for the rest of the session: log it (the first few
            # times, then now and then) and try again shortly.
            self._failures += 1
            if self._failures <= 3 or self._failures % 100 == 0:
                logger.error(f"Speaking overlay hiccup #{self._failures}: {e}", exc_info=True)
            try:
                self.window.after(500, self._tick)
            except tk.TclError:
                self.active = False

    def _push(self, image: Image.Image, opacity: float):
        """Hand one RGBA frame to Windows as the window's whole content."""
        user32, gdi32 = self._user32, self._gdi32
        width, height = image.size
        data = _to_premultiplied_bgra(image)

        header = _BITMAPINFOHEADER()
        header.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        header.biWidth, header.biHeight = width, -height          # negative: top row first
        header.biPlanes, header.biBitCount = 1, 32

        screen_dc = user32.GetDC(None)
        memory_dc = gdi32.CreateCompatibleDC(screen_dc)
        bits = ctypes.c_void_p()
        bitmap = gdi32.CreateDIBSection(memory_dc, ctypes.byref(header), 0, ctypes.byref(bits), None, 0)
        try:
            if not bitmap or not bits:
                raise ctypes.WinError(ctypes.get_last_error())
            ctypes.memmove(bits, data, len(data))
            previous = gdi32.SelectObject(memory_dc, bitmap)
            size = wintypes.SIZE(width, height)
            origin = wintypes.POINT(0, 0)
            blend = _BLENDFUNCTION(0, 0, max(0, min(255, round(opacity * 255))), 1)
            shown = user32.UpdateLayeredWindow(self.hwnd, screen_dc, None, ctypes.byref(size), memory_dc,
                                               ctypes.byref(origin), 0, ctypes.byref(blend), _ULW_ALPHA)
            gdi32.SelectObject(memory_dc, previous)
            if not shown:
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            if bitmap:
                gdi32.DeleteObject(bitmap)
            gdi32.DeleteDC(memory_dc)
            user32.ReleaseDC(None, screen_dc)


# ============================================================================
# DEMO: python ui\speaking_overlay.py
# She speaks for 3 s in every mood in turn (talk, danger, then each face), resting 2 s between.
# "Move Maria" lets you drag her and scroll over her to resize, like the button in the Status window.
# ============================================================================
if __name__ == "__main__":
    import math

    root = tk.Tk()
    root.title("Overlay demo - close this window to stop")
    root.geometry("420x110+40+40")
    tk.Label(root, text="Look at the bottom-right corner of the screen (or where you moved her).").pack(pady=(14, 6))
    SpeakingOverlay(root)
    buttons = tk.Frame(root)
    buttons.pack()
    move = tk.Button(buttons, text="Move Maria", width=14, command=toggle_move_mode)
    move.pack(side=tk.LEFT, padx=4)
    tk.Button(buttons, text="Reset position", width=14, command=reset_place).pack(side=tk.LEFT, padx=4)
    on_move_mode_change(lambda moving: move.config(text="Done moving" if moving else "Move Maria"))

    def fake_speech():
        while True:
            for mood in ("talk", "alarm") + maria_sprite.FACES:
                wave_shape = [abs(math.sin(i * 0.45)) * random.uniform(0.3, 1.0) for i in range(90)]
                speech_state.begin(wave_shape, mood=mood)
                time.sleep(3)
                speech_state.end()
                time.sleep(2)

    threading.Thread(target=fake_speech, daemon=True).start()
    root.mainloop()
