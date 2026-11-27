"""The brain of the live test window for the screen text reader (no window code in here).

`ScreenTextMonitor.step(picture)` runs the real reader on one picture of the game and returns a
`Snapshot`: which boxes of the screen have text right now, what the text says, how long reading
took, and which new facts Maria would have received. The window (ui/screen_text_window.py) only
draws that snapshot.

The picture should be the game window at its REAL size (see `grab_full_size`), not the 720 px
copy the detectors use: the text is sharp there, and the GUI scale follows from the real size.

Safety: everything read from the screen is untrusted text. It is only shown, never acted on.
"""
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

from PIL import Image

from core import screen_text as st
from core.pixel_font_reader import PixelFontReader, load_font

log = logging.getLogger(__name__)

# What each area is called on the board, and the order the cards are shown in.
AREA_TITLES = {
    "subtitles": "Subtitle box",
    "item_name": "Item name box",
    "chat": "Chat box",
    "death_screen": "Death screen box",
    "toast": "Advancement toast box",
}
DISPLAY_ORDER = tuple(AREA_TITLES)

NO_GAME_MESSAGE = ("No picture from Minecraft right now (not open, minimised, covered, or not "
                   "answering).")
NO_FONT_MESSAGE = ("The Minecraft font could not be found, so nothing can be read. Set the "
                   "MARIA_MINECRAFT_JAR environment variable to your game's .jar file.")


def shrink_divisor(scale: int, min_pixels: int = 3) -> int:
    """By how much to shrink the picture before reading, for a big GUI scale (6 or more).

    Best is a whole divisor k of the scale: then every font pixel becomes exactly scale / k
    picture pixels and the letters stay perfectly sharp. Take the largest such k that still
    leaves at least `min_pixels` (3) per font pixel (fewer pixels = faster). Measured with the
    real font at scales 6 to 10: 2 px per font pixel reads worse (scale 8: 38 of 48 right
    instead of 46; scale 10: 51 of 60 instead of 60), so 3 is the minimum. A scale with no such
    divisor (7, a prime) falls back to scale // 3, about 3 px. Below 6: read at full size.
    Scale 10 gives k = 2 (5 px); the old scale // 3 = 3 was not a whole divisor and misread."""
    if scale < 6:
        return 1
    ks = [k for k in range(2, scale) if scale % k == 0 and scale / k >= min_pixels]
    return max(ks) if ks else scale // 3


@dataclass
class Snapshot:
    """Everything the window needs to draw one update."""
    message: str = ""                                   # why nothing is shown, or ""
    picture_size: Optional[Tuple[int, int]] = None      # the picture the reader was given
    gui_scale: Optional[int] = None                     # the GUI scale it used
    scale_is_auto: bool = True
    read_ms: float = 0.0                                # how long reading this picture took
    areas: Dict[str, List[str]] = field(default_factory=dict)   # only the boxes that have text
    facts: List[st.ScreenFact] = field(default_factory=list)    # recent new facts, newest first

    def signature(self) -> tuple:
        """Changes only when something the window shows changes (so it can skip redrawing)."""
        return (self.message, self.picture_size, self.gui_scale, self.scale_is_auto,
                tuple((k, tuple(v)) for k, v in self.areas.items()),
                tuple(f.as_tuple() + (f.subject,) for f in self.facts))


class ScreenTextMonitor:
    def __init__(self, reader=None, load: Callable = load_font,
                 now: Callable[[], float] = time.monotonic, facts_kept: int = 30):
        self.message_no_font = ""
        if reader is None:
            font = load()
            if font is None:
                self.message_no_font = NO_FONT_MESSAGE
            else:
                reader = PixelFontReader(font)
        self.reader = reader
        self._now = now
        self._screen: Optional[st.ScreenTextReader] = None
        self._screen_key = None
        self._lines: Dict[str, List[str]] = {}
        self.facts: Deque[st.ScreenFact] = deque(maxlen=facts_kept)
        self.last_new: List[st.ScreenFact] = []        # the facts that were new in the last step

    def _screen_reader(self, gui_scale: Optional[int],
                       game_size: Optional[Tuple[int, int]] = None) -> st.ScreenTextReader:
        key = (gui_scale, game_size)
        if self._screen is None or self._screen_key != key:
            self._screen = st.ScreenTextReader(self.reader, gui_scale=gui_scale, now=self._now,
                                               game_size=game_size)
            self._screen.on_area = self._on_area
            self._screen_key = key
            self._lines.clear()                        # a new scale or size: read every area again
        return self._screen

    def _on_area(self, name: str, lines: List[str]) -> None:
        self._lines[name] = [str(x) for x in lines]

    def step(self, picture: Optional[Image.Image], gui_scale: Optional[int] = None) -> Snapshot:
        """Read one picture. `gui_scale` None = Minecraft's Auto scale; a number = the player's
        own setting. Returns what to show; never raises for a missing game or font."""
        if self.reader is None:
            return Snapshot(message=self.message_no_font or NO_FONT_MESSAGE)
        if picture is None:
            # Often only a short gap (one capture failed, the game did not answer). Clear what
            # is shown, but KEEP the reader: it remembers the held item and the facts already
            # seen, so they do not come back as "new" when the picture returns. The reader is
            # only replaced when the scale or picture size changes (see _screen_reader).
            self._lines.clear()
            self.last_new = []
            if self._screen is not None:
                for name in st.REGIONS:                # re-read every area next time, so the
                    self._screen._changes.forget(name) # board fills again even if unchanged
            return Snapshot(message=NO_GAME_MESSAGE, facts=list(self.facts))
        w, h = picture.size
        scale, _, _ = st._scale_and_game(w, h, gui_scale, None)
        started = time.perf_counter()
        # A big GUI scale (6 or more) makes the text huge: every font pixel is a 6x6 block. Read a
        # copy shrunk by a whole number (the text stays just as sharp, with a fraction of the
        # pixels to look at); `game_size` tells the reader the real size so the boxes still land.
        k = shrink_divisor(scale)
        if k > 1:
            small = picture.resize((max(1, w // k), max(1, h // k)), Image.BOX)
            new = self._screen_reader(gui_scale, (w, h)).process(small)
        else:
            new = self._screen_reader(gui_scale).process(picture)
        elapsed = (time.perf_counter() - started) * 1000.0
        self.last_new = list(new)
        for fact in new:
            self.facts.appendleft(fact)                # newest first
        return Snapshot(
            picture_size=(w, h), gui_scale=scale, scale_is_auto=gui_scale is None,
            read_ms=elapsed,
            areas={name: list(self._lines[name]) for name in DISPLAY_ORDER if self._lines.get(name)},
            facts=list(self.facts))


class ReadLog:
    """Keeps a record of the test, so we can look at it later (the window hides from capture).

    In `logs/screen_text_<time>/`: `reads.txt` (every time the text changed: time, scale, what each
    box read) and, for each such change, `NNN_full.png` (the game window only) plus one crop per
    box (`NNN_toast.png`...). A picture is also saved when the toast corner changes a lot, even if
    nothing was read there: that is how a missed achievement shows up. At most `max_events`
    events are kept, so it cannot fill the disk. Only the Minecraft window is ever saved."""

    TOAST_CHANGE = 25.0          # mean brightness change of the toast corner that counts as "something appeared"
    MAX_TOAST_EVENTS = 60        # extra pictures kept after max_events, only for the toast corner
    TOAST_COOLDOWN = 4.0         # seconds between pictures saved only because of the toast corner

    def __init__(self, folder=None, max_events: int = 150):
        self._last_toast_save = -1e9
        self._n_toast = 0
        import pathlib
        if folder is None:
            stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            folder = pathlib.Path(__file__).resolve().parent.parent / "logs" / f"screen_text_{stamp}"
        self.folder = pathlib.Path(folder)
        self.max_events = max_events
        self._n = 0
        self._last_sig = None
        self._last_toast = None

    def _toast_changed(self, picture: Image.Image, scale: int) -> bool:
        try:
            import numpy as np
            box = st.region_box("toast", *picture.size, gui_scale=scale)
            small = np.asarray(picture.crop(box).convert("L").resize((40, 8)), dtype=np.float32)
            changed = (self._last_toast is not None
                       and float(np.abs(small - self._last_toast).mean()) > self.TOAST_CHANGE)
            self._last_toast = small
            return changed
        except Exception:
            return False

    def record(self, picture: Optional[Image.Image], snap: Snapshot) -> None:
        """Save one event if the text changed (or the toast corner changed). Never raises."""
        try:
            if picture is None or snap.picture_size is None:
                return
            toast = self._toast_changed(picture, snap.gui_scale or 1)
            now = time.monotonic()
            if toast and now - self._last_toast_save < self.TOAST_COOLDOWN:
                toast = False                    # the world moving behind the corner is not a toast
            # The toast corner has its own allowance: a busy run (subtitles all the time) must
            # not use up the log before the one achievement popup shows.
            if self._n >= self.max_events and not (toast and self._n_toast < self.MAX_TOAST_EVENTS):
                return
            sig = tuple((k, tuple(v)) for k, v in snap.areas.items())
            if sig == self._last_sig and not toast:
                return
            if toast:
                self._last_toast_save = now
                self._n_toast += 1
            self._last_sig = sig
            self._n += 1
            self.folder.mkdir(parents=True, exist_ok=True)
            tag = f"{self._n:03d}"
            picture.save(self.folder / f"{tag}_full.jpg", quality=90)   # JPEG: 10x smaller
            for name in st.REGIONS:
                picture.crop(st.region_box(name, *picture.size, gui_scale=snap.gui_scale)
                             ).save(self.folder / f"{tag}_{name}.png")
            with open(self.folder / "reads.txt", "a", encoding="utf-8") as f:
                f.write(f"#{tag} {time.strftime('%H:%M:%S')} picture {snap.picture_size[0]}x"
                        f"{snap.picture_size[1]} GUI scale {snap.gui_scale} read {snap.read_ms:.0f} ms"
                        f"{'  [toast corner changed]' if toast else ''}\n")
                for name in DISPLAY_ORDER:
                    for line in snap.areas.get(name, []):
                        f.write(f"    {AREA_TITLES[name]}: {line}\n")
                if not snap.areas:
                    f.write("    (nothing read)\n")
        except Exception:
            log.exception("could not write the read log")


def grab_full_size() -> Optional[Image.Image]:
    """The Minecraft window at its real size, or None when it cannot be captured safely.

    This reuses the app's own capture code (same privacy rules: only the game window, never
    anything covering it) but skips the shrink to 720 px high."""
    try:
        from core import screenshot
        import config
        if getattr(config, "CAPTURE_ONLY_GAME", True):
            return screenshot._capture_game()
        import mss
        from core import capture_visibility
        with capture_visibility.hidden_for_grab() as grab, mss.mss() as sct:
            screen = sct.monitors[1]
            shot = sct.grab(screen)
            return grab.paint_out(Image.frombytes("RGB", (shot.width, shot.height), shot.rgb, "raw", "RGB"),
                                  screen["left"], screen["top"])
    except Exception:
        log.exception("could not capture the game picture")
        return None
