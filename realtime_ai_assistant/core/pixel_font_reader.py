"""Pixel-font reader: reads Minecraft's own text by matching the letter shapes of the game font.

Minecraft draws every letter from one fixed bitmap font, one font pixel = one "GUI unit" on the
screen. If we know how many picture pixels one unit takes (`pixels_per_unit`), we can shrink the
crop so that one unit becomes one cell, and then every letter is an exact little bit pattern that
can be matched. This works on the shrunken 720 px picture too, as long as the scale is known.

The font pictures belong to Mojang. They are read from the player's own Minecraft files when the
app starts (see `load_font`); nothing is copied into this project, and the files are never
committed or put into the tester zip.

Safety: this module only turns pixels into text. Whatever it reads is untrusted screen text and
goes through `core/screen_text.py`, which treats it as quoted data.
"""
import io
import logging
import math
import os
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

CELL = 8                      # every glyph is 8 font pixels tall
SPACE_ADVANCE = 4             # a space moves the pen 4 font pixels
MAX_COST_PER_PIXEL = 0.35     # a line is rejected when it is explained worse than this
_GLYPH_PENALTY = 0.05         # tiny cost per glyph, so noise is not "explained" by extra letters
_PHASES = 4                   # pixel offsets tried per axis when shrinking to one cell per unit
# Sane picture pixels per font pixel. Below 1 a letter is smaller than one picture pixel and
# cannot be read (and shrinking would blow the crop up to a huge array); above 16 is no real
# screen. Anything outside this range (or inf / NaN) means "do not read".
MIN_PIXELS_PER_UNIT = 1.0
MAX_PIXELS_PER_UNIT = 16.0
_SHORT_LINE_MIN_BRIGHT = 120  # a short line found by the fallback must be at least this bright
_MIN_BAND_ROWS = 3           # a text line is at least 3 font pixels tall; thinner = stripes/noise
MAX_BANDS_PER_READ = 24       # at most this many line candidates are decoded in one read
TIME_BUDGET_S = 0.8           # stop after this long and return what was read so far
# A line with no letter or digit at all (only symbols) is easy to "read" from specks of
# background, so it must be explained clearly better than a normal line (0.35) to be kept.
# Measured: crisp "?!" and "!!! ???" cost 0.16 per lit cell; ":)" 0.01.
_SYMBOL_LINE_MAX_COST = 0.2
# Symbols that real text often has on its own at a line end ("- 5", "<Steve> :)", "Run!",
# the subtitle arrows). Other lone symbols there are usually specks of background (see `_tidy`).
_KEEP_SYMBOLS = set("-:;!?<>")
# Kept only when they stand alone as the whole word ("* Steve waves" is an emote, "50 %"):
# inside a 2-symbol word, as in "'*", they are specks, like the real-capture junk "`*".
_KEEP_ALONE = {"*", "%"}
# A real space is 4 units (measured on the real captures: 25 of 25 word gaps were 4; the specks
# sat 8 to 116 units away). A gap of 7 or more is not one space.
# Areas that only hold real words: a line must be at least this share letters, digits and spaces.
_WORDS_ONLY = {"item_name": 0.7, "death_screen": 0.5, "toast": 0.5}


def _mostly_letters(text: str, share: float) -> bool:
    """Has a letter or digit, and at least `share` of the characters are letters, digits, spaces
    or the few marks real names carry ( ' ! : , - . ) )."""
    if sum(c.isalnum() for c in text) < 3:     # the shortest real names are 3 letters (Egg, Bow)
        return False
    real = sum(c.isalnum() or c in " '!:-" for c in text)
    return real / len(text) >= share


_ITEM_MAX_GAP = 12                # widest empty stretch (font pixels) inside one item name
_ITEM_CENTRE_UNITS = 200          # width (font pixels) of the middle part of the item name box read first
_WIDE_GAP = 7

# Minecraft chat colours (and the advancement toast title colours), each scaled so that its
# brightest channel is 255. A coloured text pixel, even a slightly faded one, keeps this "colour
# shape". Leaves, grass, dirt and sky do not match any of them closely. Dark blue and blue are
# left out on purpose: they look too much like blue wool and water, and are rare in chat.
_PALETTE_LEVELS = (0, 85, 136, 170, 255)
_CHAT_COLOUR_SHAPES = [
    (85, 255, 85),    # green 55FF55 (advancement names in chat)
    (85, 255, 255),   # aqua 55FFFF
    (255, 85, 85),    # red FF5555
    (255, 85, 255),   # light purple FF55FF
    (255, 255, 85),   # yellow FFFF55 ("joined the game")
    (255, 170, 0),    # gold FFAA00
    (0, 255, 0),      # dark green 00AA00
    (0, 255, 255),    # dark aqua 00AAAA
    (255, 0, 0),      # dark red AA0000
    (255, 0, 255),    # dark purple AA00AA
    (255, 255, 0),    # toast title yellow
    (255, 136, 255),  # toast title pink (challenges)
]
_COLOUR_TOLERANCE = 25        # per channel, after scaling
_COLOUR_MIN_BRIGHT = 150      # brightest channel; darker coloured pixels are not taken as text


def _colour_lookup_tables() -> Tuple[np.ndarray, np.ndarray]:
    """Lookup tables for the coloured-text test: value 0..255 -> nearest palette level (or none),
    and level triple -> allowed. Tables keep the test to a few fast whole-array steps."""
    level_of = np.zeros(256, np.int16)                 # 0 = not near any level
    for v in range(256):
        near = [i for i, lv in enumerate(_PALETTE_LEVELS) if abs(v - lv) <= _COLOUR_TOLERANCE]
        if near:                                       # levels 136 and 170 overlap: pick nearest
            level_of[v] = 1 + min(near, key=lambda i: abs(v - _PALETTE_LEVELS[i]))
    n = len(_PALETTE_LEVELS) + 1
    allowed = np.zeros(n ** 3, bool)
    for shape in _CHAT_COLOUR_SHAPES:
        a, b, c = (1 + _PALETTE_LEVELS.index(v) for v in shape)
        allowed[(a * n + b) * n + c] = True
    return level_of, allowed


_LEVEL_OF, _ALLOWED_SHAPE = _colour_lookup_tables()


def _valid_u(u) -> Optional[float]:
    """The scale as a float if it is usable, else None (see MIN/MAX_PIXELS_PER_UNIT)."""
    try:
        u = float(u)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(u) or not MIN_PIXELS_PER_UNIT <= u <= MAX_PIXELS_PER_UNIT:
        return None
    return u


def _why_refused(u) -> Tuple[str, str]:
    """Plain words for the log: (why `_valid_u` refused this scale, what to do about it)."""
    bug = "This is a bug in how the scale is worked out; please report it with the log."
    try:
        u = float(u)
    except (TypeError, ValueError):
        return "not a number", bug
    if not math.isfinite(u):
        return "not a finite number", bug
    if u < MIN_PIXELS_PER_UNIT:
        return (f"below {MIN_PIXELS_PER_UNIT} (the letters are smaller than one picture pixel)",
                "Use a bigger GUI scale in Minecraft, or capture a bigger picture.")
    return f"above {MAX_PIXELS_PER_UNIT} (no real screen is that big)", bug


class Font:
    """Glyph bit patterns: char -> float array of shape (CELL, width) with 0/1 cells."""

    def __init__(self, glyphs: Dict[str, np.ndarray], space_advance: int = SPACE_ADVANCE):
        self.space_advance = space_advance
        self.glyphs: Dict[str, np.ndarray] = {}
        for ch, g in glyphs.items():
            g = np.asarray(g, dtype=np.float32)
            if g.ndim != 2 or g.shape[0] != CELL or g.shape[1] < 1:
                raise ValueError(f"glyph {ch!r} must be {CELL} rows tall, got {g.shape}")
            self.glyphs[ch] = g
        # every glyph is followed by one blank column (the 1-unit gap between letters)
        self.padded = {ch: np.hstack([g, np.zeros((CELL, 1), np.float32)])
                       for ch, g in self.glyphs.items()}
        self.sums = {ch: float(g.sum()) for ch, g in self.glyphs.items()}
        # The same glyphs packed into arrays, so one matrix product scores every glyph at every
        # column at once (much faster than one template match per glyph).
        self.chars: List[str] = list(self.padded)
        self.max_width = max((p.shape[1] for p in self.padded.values()), default=1)
        bank = np.zeros((len(self.chars), CELL, self.max_width), np.float32)
        for i, ch in enumerate(self.chars):
            bank[i, :, :self.padded[ch].shape[1]] = self.padded[ch]
        self.bank = bank.reshape(len(self.chars), CELL * self.max_width).T   # (cells, glyphs)
        self.sum_array = np.array([self.sums[ch] for ch in self.chars], np.float64)
        # Glyphs grouped by width (keeping the font's order inside each group): the decoder
        # only needs the best glyph of each width at each column, and there are only ~6 widths.
        groups: Dict[int, List[int]] = {}
        for i, ch in enumerate(self.chars):
            groups.setdefault(self.padded[ch].shape[1], []).append(i)
        self.width_groups: List[Tuple[int, np.ndarray]] = [
            (w, np.array(idx)) for w, idx in groups.items()]


def font_from_atlas(atlas: Image.Image) -> Font:
    """Build the glyphs from Minecraft's 128x128 `ascii.png` (16 x 16 cells of 8 x 8)."""
    rgba = np.asarray(atlas.convert("RGBA"))
    if rgba.shape[0] < 128 or rgba.shape[1] < 128:
        raise ValueError(f"font atlas is too small: {atlas.size}")
    ink = rgba[:, :, 3] > 127
    glyphs = {}
    for code in range(33, 127):
        row, col = divmod(code, 16)
        cell = ink[row * CELL:(row + 1) * CELL, col * CELL:(col + 1) * CELL]
        cols = np.flatnonzero(cell.any(axis=0))
        if cols.size == 0:
            continue
        glyphs[chr(code)] = cell[:, :cols[-1] + 1].astype(np.float32)
    return Font(glyphs)


def _jar_candidates() -> List[Path]:
    found = []
    env = os.environ.get("MARIA_MINECRAFT_JAR", "").strip()
    if env:
        found.append(Path(env))
    roots = [Path.home() / "curseforge" / "minecraft" / "Install" / "versions"]
    appdata = os.environ.get("APPDATA")
    if appdata:
        roots.append(Path(appdata) / ".minecraft" / "versions")
    for root in roots:
        if root.is_dir():
            found.extend(sorted(root.glob("*/*.jar"), reverse=True))
    return found


def load_font(source: Optional[os.PathLike] = None) -> Optional[Font]:
    """Read the game font from a Minecraft .jar (or a loose ascii.png). With no `source`, look in
    the usual places (or the MARIA_MINECRAFT_JAR environment variable). None if not found."""
    paths = [Path(source)] if source else _jar_candidates()
    for path in paths:
        try:
            if path.suffix.lower() == ".png":
                return font_from_atlas(Image.open(path))
            with zipfile.ZipFile(path) as jar:
                data = jar.read("assets/minecraft/textures/font/ascii.png")
            return font_from_atlas(Image.open(io.BytesIO(data)))
        except Exception as e:                          # not a game jar: try the next one
            log.debug("no font in %s: %s", path, e)
    return None


def render_bitmap(font: Font, text: str) -> np.ndarray:
    """The text as one 0/1 bitmap, one cell per font pixel (CELL rows). For tests and measuring."""
    columns: List[np.ndarray] = []
    for ch in text:
        if ch == " ":
            columns.append(np.zeros((CELL, font.space_advance), np.float32))
        else:
            columns.append(font.padded[ch])
    return np.hstack(columns) if columns else np.zeros((CELL, 0), np.float32)


class PixelFontReader:
    """Implements the TextReader interface of core/screen_text.py for Minecraft text.

    Call `set_pixels_per_unit(u)` (ScreenTextReader does this for every picture) before `read`.
    `read` returns [] when there is nothing to read (no or bad scale, tiny or blank crop). A real
    bug raises, so ScreenTextReader can log it (rarely) and try the same picture again."""

    def __init__(self, font: Font, pixels_per_unit: Optional[float] = None,
                 max_cost: float = MAX_COST_PER_PIXEL, time_budget: float = TIME_BUDGET_S,
                 max_bands: int = MAX_BANDS_PER_READ):
        self.font = font
        self.u = _valid_u(pixels_per_unit)
        self.max_cost = max_cost
        self.time_budget = time_budget
        self.max_bands = max_bands
        self._refused_logged: set = set()           # scale values already warned about
        self._small_logged = False

    def set_pixels_per_unit(self, u: float) -> None:
        # A bad value (0, negative, inf, NaN, absurdly small or big) switches reading off
        # instead of failing later on every picture.
        self.u = _valid_u(u)
        # ScreenTextReader calls this for every picture, so each message is logged only once
        # (per refused value), not 10 times a second. Without the message the reader would
        # just go quiet and nobody would know why.
        if self.u is None and u is not None:
            key = repr(u)                            # repr: NaN is not equal to itself
            if key not in self._refused_logged and len(self._refused_logged) < 16:
                self._refused_logged.add(key)
                why, fix = _why_refused(u)
                log.warning("Game text reading is OFF: the text scale %s (picture pixels per "
                            "font pixel) is %s. %s", key, why, fix)
        elif self.u is not None and self.u < 2.0 and not self._small_logged:
            self._small_logged = True
            log.info("Game text is small in the picture (%.2f picture pixels per font pixel): "
                     "reading will be poor. A bigger GUI scale helps.", self.u)

    # ------------------------------------------------------------ pixels -> one bit per unit
    @staticmethod
    def _pixel_maps(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Four maps for every pixel: (brightness, is-grey-white, brightest channel,
        is-chat-coloured). Most text is white or faded grey. Coloured text (a green advancement
        name, a yellow 'joined the game') has the colour shape of one of the chat colours; for
        those pixels the brightest channel is used as brightness, because the mean of pure
        green is only about half of white and would sit right on the limits.
        Worked out channel by channel on the small 8-bit numbers, which is much faster than
        max/min/mean over a big array of 32-bit numbers (this runs on every picture)."""
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        mx = np.maximum(np.maximum(r, g), b)
        spread = mx - np.minimum(np.minimum(r, g), b)            # 0..255, never negative
        lum = (r.astype(np.uint16) + g + b) / 3.0
        grey = spread <= 30
        colour = np.zeros(mx.shape, bool)
        # Only bright, clearly not-grey pixels can be coloured text: this skips most pixels.
        cand = (mx >= _COLOUR_MIN_BRIGHT) & (spread > 30)
        if cand.any():
            p = rgb[cand].astype(np.int32)
            m = mx[cand].astype(np.int32)[:, None]
            scaled = (p * 255 + m // 2) // m                     # brightest channel -> 255
            lv = _LEVEL_OF[np.clip(scaled, 0, 255)]
            n = len(_PALETTE_LEVELS) + 1
            colour[cand] = _ALLOWED_SHAPE[(lv[:, 0] * n + lv[:, 1]) * n + lv[:, 2]]
        return lum, grey, mx.astype(np.float64), colour

    @staticmethod
    def _units(mask: np.ndarray, u: float) -> Optional[Tuple[np.ndarray, int]]:
        """Shrink so that one font pixel is one cell, trying a few pixel offsets (the text does
        not start on a unit boundary of the crop), and keep the crispest result. Returns the 0/1
        cells and the pixel row where the grid starts. `u` is passed in (not read from self.u)
        so a new scale set by another thread during a read cannot change that read halfway."""
        best, best_score, best_oy = None, -1.0, 0
        for iy in range(_PHASES):
            for ix in range(_PHASES):
                oy, ox = int(round(iy * u / _PHASES)), int(round(ix * u / _PHASES))
                sub = mask[oy:, ox:]
                w, h = int(sub.shape[1] / u), int(sub.shape[0] / u)
                if w < 3 or h < 3:
                    continue
                small = cv2.resize(sub, (w, h), interpolation=cv2.INTER_AREA)
                score = float(np.abs(small - 0.5).mean())
                if score > best_score:
                    best, best_score, best_oy = small, score, oy
        return None if best is None else ((best >= 0.5).astype(np.float32), best_oy)

    @staticmethod
    def _bands(units: np.ndarray) -> List[Tuple[int, int]]:
        """Runs of rows that contain text cells. A line is at most CELL + 1 rows tall, and at
        least _MIN_BAND_ROWS: thinner runs are stripes or specks, never a line of letters, and
        rejecting them here saves the slow decoding."""
        rows = units.sum(axis=1) > 0
        out, r = [], 0
        while r < len(rows):
            if not rows[r]:
                r += 1
                continue
            r0 = r
            while r < len(rows) and rows[r]:
                r += 1
            if units[r0:r].sum() >= 4 and _MIN_BAND_ROWS <= r - r0 <= CELL + 1:
                out.append((r0, r - 1))
        return out

    # ------------------------------------------------------------ one text line
    def _decode(self, seg: np.ndarray) -> Tuple[float, str]:
        """Best explanation of one CELL-row strip as letters. Returns (cost, text): the cost is
        the number of cells that the chosen letters get wrong or leave unexplained.

        Dynamic programming from left to right: cost[x] is the cheapest way to explain the
        first x columns, either by leaving a column blank or by placing a glyph there."""
        font = self.font
        ink = np.flatnonzero(seg.any(axis=0))
        if ink.size == 0:
            return 0.0, ""
        # Only the columns with ink (plus a margin) need decoding: a blank column costs nothing
        # either way, so the answer is the same and much less work. The left margin is one
        # glyph wide, because a glyph's own blank columns may start before the first ink.
        lo = max(0, int(ink[0]) - font.max_width)
        hi = int(ink[-1]) + 1
        seg = seg[:, lo:hi]
        width = seg.shape[1]
        wmax = font.max_width
        pad = np.pad(seg, ((0, 0), (0, wmax))).astype(np.float32)
        colsum = pad.sum(axis=0).astype(np.float64)
        csum = np.concatenate([[0.0], np.cumsum(colsum)])
        # every glyph against every start column at once: (columns, glyphs) overlap counts
        windows = np.lib.stride_tricks.sliding_window_view(pad, wmax, axis=1)[:, :width, :]
        windows = np.ascontiguousarray(windows.transpose(1, 0, 2)).reshape(width, -1)
        corr = (windows @ font.bank).astype(np.float64)
        x = np.arange(width)
        best_cost: List[List[float]] = []                # per width: cheapest glyph at each x
        best_char: List[List[int]] = []
        widths: List[int] = []
        for w, idx in font.width_groups:
            window = (csum[x + w] - csum[x])[:, None]
            # wrong cells = ink not covered + glyph cells on blank = window + sum - 2 * overlap
            mism = window + font.sum_array[idx][None, :] - 2.0 * corr[:, idx] + _GLYPH_PENALTY
            # On a tie inside this width group the glyph that comes first in the font wins.
            # Between glyphs of DIFFERENT widths there is no font-order rule: the loop below
            # checks the width groups in turn and keeps the first one that is strictly cheaper
            # (and two widths usually end at different columns anyway).
            pick = mism.argmin(axis=1)
            best_cost.append(mism[x, pick].tolist())     # plain lists: fast in the loop below
            best_char.append(idx[pick].tolist())
            widths.append(w)
        col = colsum[:width].tolist()
        inf = float("inf")
        cost = [inf] * (width + 1)
        back: List[Optional[Tuple[int, int]]] = [None] * (width + 1)   # (from x, glyph or -1)
        cost[0] = 0.0
        groups = list(zip(widths, best_cost, best_char))
        for x0 in range(width):
            c0 = cost[x0]
            c = c0 + col[x0]                             # leave this column unexplained / blank
            if c < cost[x0 + 1]:
                cost[x0 + 1], back[x0 + 1] = c, (x0, -1)
            for w, bc, bch in groups:
                nx = x0 + w if x0 + w < width else width
                c = c0 + bc[x0]
                if c < cost[nx]:
                    cost[nx], back[nx] = c, (x0, bch[x0])
        placed: List[Tuple[int, str]] = []
        x0 = width
        while x0 > 0 and back[x0] is not None:
            prev, gi = back[x0]
            if gi >= 0:
                placed.append((prev, font.chars[gi]))
            x0 = prev
        placed.reverse()
        text, pen = "", None
        for start, ch in placed:
            if pen is not None and start - pen >= 3:
                # One space is 4 units. A much wider gap is written as two spaces, so `_tidy`
                # can tell a symbol that stands far away from the text (a speck of background)
                # from a real word. `_tidy` turns it back into one space.
                text += "  " if start - pen >= _WIDE_GAP else " "
            text += ch
            pen = start + font.padded[ch].shape[1]
        return cost[width], text

    def _read_band(self, units: np.ndarray, r0: int, r1: int) -> str:
        """Try every position the 8-row letter cell could have over the rows r0..r1."""
        best_cost, best_text, best_fg = float("inf"), "", 0.0
        pad = np.pad(units, ((CELL, CELL), (0, 0)))
        band_fg = float(units[r0:r1 + 1].sum())
        # The cell may sit one row off the band: shrinking a picture can add a faint row of
        # blur above or below the text. Cells left outside the cell count as unexplained.
        for top in range(r1 - CELL, r0 + 2):
            seg = pad[top + CELL: top + 2 * CELL, :]
            cost, text = self._decode(seg)
            cost += band_fg - float(seg.sum())
            if cost < best_cost:
                best_cost, best_text, best_fg = cost, text, float(seg.sum())
        if not best_text or best_fg == 0 or best_cost > self.max_cost * best_fg:
            return ""
        if not any(c.isalnum() for c in best_text) and best_cost > _SYMBOL_LINE_MAX_COST * best_fg:
            return ""                                    # only symbols, and not a crisp match
        return self._tidy(best_text)

    @staticmethod
    def _is_centred(cells: np.ndarray, r0: int, r1: int, tolerance: float = 0.06) -> bool:
        """Is the line in rows r0..r1 centred in the box? The held item name always is (the
        game centres it above the hotbar); chat lines start at the left edge of the screen and
        reach into the same box. The middle of the line's ink (the 10 % and 90 % points of it,
        so a few background specks do not move it) must be within `tolerance` of the middle. The
        box is as wide as the screen, so its middle is the screen's middle; a chat line (at most
        320 units from the left edge) has its middle well to the left."""
        ink = cells[r0:r1 + 1].sum(axis=0)
        total = float(ink.sum())
        if total <= 0 or cells.shape[1] == 0:
            return False
        if ink[0] > 0 or ink[-1] > 0:
            return False          # runs into the box edge: a long chat line crossing the box
        lit = np.flatnonzero(ink)
        if lit.size > 1 and int(np.diff(lit).max()) > _ITEM_MAX_GAP:
            return False          # two texts far apart (chat on the left, a subtitle on the right)
        cum = np.cumsum(ink) / total
        left, right = int(np.searchsorted(cum, 0.10)), int(np.searchsorted(cum, 0.90))
        return abs((left + right) / 2.0 / cells.shape[1] - 0.5) <= tolerance

    @staticmethod
    def _tidy(text: str) -> str:
        """Drop stray symbols at either end of a line ('@,' or "'*" read from specks of
        background next to the text). Careful, because real text has symbols too ("- 5",
        "<Steve> :)", "!!! ... ???"). An end word is dropped only when:
          - it has no letter or digit, is not a subtitle arrow ('<' first, '>' last), and the
            rest of the line still has a letter or digit (so a line never becomes empty); and
          - it is 1-2 symbols with none of _KEEP_SYMBOLS in it and is not a lone '*' or '%'
            ('@,', "'*", '^', '#' are dropped; '-', ':)', '*', '%' are kept), or it stands
            apart from the text by a gap wider than a space (two spaces from `_decode`).
        Wide gaps are written back as one space."""
        words: List[str] = []
        wide: List[bool] = []                            # wide[i]: wide gap after words[i]
        for part in text.split(" "):
            if part:
                words.append(part)
                wide.append(False)
            elif words:
                wide[-1] = True                          # an empty part = an extra space

        def has_text(ws: List[str]) -> bool:
            return any(c.isalnum() for w in ws for c in w)

        def stray(word: str, wide_gap: bool, arrow: str) -> bool:
            if any(c.isalnum() for c in word) or word == arrow:
                return False
            if wide_gap:
                return True
            if word in _KEEP_ALONE or any(c in _KEEP_SYMBOLS for c in word):
                return False
            return len(word) <= 2

        while len(words) > 1 and stray(words[0], wide[0], "<") and has_text(words[1:]):
            words.pop(0)
            wide.pop(0)
        while len(words) > 1 and stray(words[-1], wide[-2], ">") and has_text(words[:-1]):
            words.pop()
            wide.pop()
        return " ".join(words)

    def read(self, region: str, crop: Image.Image) -> List[str]:
        """The lines of game text in the crop, top to bottom. [] when there is nothing to read.
        Unexpected errors are NOT swallowed here (see the class note)."""
        u = _valid_u(self.u)          # read once: the whole read uses this one local value
        if u is None:
            return []
        if region == "item_name":
            # The item name box is as wide as the screen, for long names. But wide boxes of
            # bright ground (sand, snow) hide the text rows. So look at the middle part first
            # (every normal name fits in it). A long name tag touches its edges and is left out
            # there; then the whole width is read, but on the text rows found in the middle
            # part (the rows are what the sand confuses, and a name is always centred).
            half = int(_ITEM_CENTRE_UNITS * u / 2)
            mid = crop.width // 2
            if mid - half > 0 and mid + half < crop.width:
                rows: List[Tuple[int, int, int, int]] = []
                found = self._read_area(region, crop.crop((mid - half, 0, mid + half, crop.height)),
                                        u, spans_out=rows)
                if found:
                    return found
                return self._read_area(region, crop, u, spans_in=rows) if rows else []
        if region == "toast":
            # The toast has an icon on the left (and a border). A bright icon (a diamond chest
            # plate) joins the text rows into one tall band and hides the text, so read the
            # body of the toast without them first (28 units in = past the icon), then the
            # whole crop. Advancement toasts are light text on a dark panel; "New Recipes
            # Unlocked!" is the other way round (dark text on a light panel), so if nothing is
            # found, look once more with dark turned into light.
            # (The toast panel is 160 units wide and sits at the right edge; the box may be wider.
            # The icon ends 28 units in from the panel's left edge.)
            x0, y0 = max(int(28 * u), int(crop.width - 132 * u)), int(3 * u)
            if crop.width - x0 > 3 * u and crop.height - 2 * y0 > 3 * u:
                body = crop.convert("RGB").crop((x0, y0, crop.width - y0, crop.height - y0))
                lines = self._read_area(region, body, u)
                if lines:
                    return lines
                lines = self._read_area(region, crop, u)
                if lines:
                    return lines
                grey = (255 - np.asarray(body).max(axis=2)).astype(np.uint8)
                return self._read_area(region, Image.fromarray(np.stack([grey] * 3, axis=2)), u)
            return self._read_area(region, crop, u)
        if region == "death_screen":
            # "You Died!" is drawn at twice the size of every other text. Read the area at the
            # normal size, and once more at double size to find that title (only a line that
            # starts with "you died" is taken from the second read; the rest of it is noise).
            lines = self._read_area(region, crop, u)
            if not any(x.lower().startswith("you died") for x in lines):
                big = [x for x in self._read_area(region, crop, 2 * u)
                       if x.lower().startswith("you died")]
                lines = big[:1] + lines
            return lines
        return self._read_area(region, crop, u)

    def _read_area(self, region: str, crop: Image.Image, u: float, spans_in=None,
                   spans_out=None) -> List[str]:
        if not self.font.glyphs:
            return []
        started = time.perf_counter()
        rgb = np.asarray(crop.convert("RGB"))
        if rgb.shape[0] < 3 * u or rgb.shape[1] < 3 * u:
            return []                                    # too small to hold a letter
        lum, grey, bright, colour = self._pixel_maps(rgb)
        # Pass 1: find where the lines of text are. Bright limit first (clean on a busy
        # background such as stone); then a low limit, which finds faded subtitle lines on
        # their dark panel but is useless where the background itself is bright. Coloured
        # text pixels count in both passes (they are bright by definition).
        tight: List[Tuple[float, float]] = []      # where each line is (for the overlap test)
        # the same with a margin of one unit (y0, y1), plus the line's own rows (ty0, ty1)
        spans: List[Tuple[int, int, int, int]] = []
        for limit in ((115, 70) if spans_in is None else ()):
            found = self._units(((grey & (lum >= limit)) | colour).astype(np.float32), u)
            if found is None:
                continue
            cells, oy = found
            for r0, r1 in self._bands(cells):
                t0, t1 = oy + r0 * u, oy + (r1 + 1) * u
                hit = [i for i, (b0, b1) in enumerate(tight)
                       if t0 < b1 - 0.5 * u and b0 + 0.5 * u < t1]
                if hit:
                    # Found already. But a thin strip of bright background (sand, snow) can
                    # sit over the text rows and hide the real line: a clearly taller band
                    # that covers it takes its place.
                    if all((tight[i][1] - tight[i][0]) + 2 * u < (t1 - t0) for i in hit):
                        for i in reversed(hit):
                            del tight[i], spans[i]
                    else:
                        continue
                tight.append((t0, t1))
                spans.append((max(0, int(t0 - u)), min(lum.shape[0], int(t1 + u) + 1),
                              int(t0), int(math.ceil(t1))))
        if spans_in is not None:
            spans = list(spans_in)                 # rows found on the middle part of the box
        if spans_out is not None:
            spans_out.extend(spans)
        lines: List[Tuple[int, str]] = []
        decoded = 0

        def out_of_work() -> bool:
            # A hard cap on work per read, so a strange picture (stripes, a big grey pattern)
            # can never hold the app up. The caller then gets what was read so far.
            if decoded >= self.max_bands or time.perf_counter() - started > self.time_budget:
                log.debug("pixel-font reader stopped early on area %s", region)
                return True
            return False

        for y0, y1, ty0, ty1 in sorted(spans):
            if out_of_work():
                break
            # Pass 2: each line gets its own limit. Subtitles fade to dim grey, so one limit
            # for the whole area would lose the faded lines.
            sl, sg = lum[y0:y1], grey[y0:y1]
            sb, sc = bright[y0:y1], colour[y0:y1]
            # The line's brightness: the brightest 1 % of the span (text is the brightest thing
            # on its dark panel, and this ignores a few bright background specks).
            values = np.concatenate([sl[sg], sb[sc]])
            if values.size == 0:
                continue
            hi = float(np.percentile(values, 99))
            if hi < 80:
                # A short line ("Hi", "ok") in a wide area is less than 1 % of the span, so the
                # dark panel decides the value above. Then look only at the pixels that were lit
                # in pass 1, in the line's own rows. This second look is only a fallback: on
                # real captures the first one is more reliable when bright background shows
                # next to a faded line. A lit "glow" below _SHORT_LINE_MIN_BRIGHT is background.
                tl, tg = lum[ty0:ty1], grey[ty0:ty1]
                lit = np.concatenate([tl[tg & (tl >= 70)], bright[ty0:ty1][colour[ty0:ty1]]])
                hi = float(np.percentile(lit, 99)) if lit.size else 0.0
                if hi < _SHORT_LINE_MIN_BRIGHT:
                    continue
            # Half of the line's brightness separates text from a dark panel. On a bright
            # background (sand, snow) the background is above that limit too and swamps the
            # letters, so a line that reads as nothing is tried again with a limit near the
            # text's own brightness (white text is brighter than sand).
            found_text = False
            for frac in (0.5, 0.88, 0.95):
                limit = max(60.0, frac * hi)
                strip = self._units(((sg & (sl >= limit)) | (sc & (sb >= limit))).astype(np.float32),
                                    u)
                if strip is None:
                    continue
                cells = strip[0]
                for s0, s1 in self._bands(cells):
                    if out_of_work():
                        return [t for _, t in sorted(lines)]
                    decoded += 1
                    text = self._read_band(cells, s0, s1)
                    if text and region == "item_name" and not self._is_centred(cells, s0, s1):
                        continue          # a chat line that reaches into this box, not the item name
                    if text:
                        lines.append((y0 + s0, text))
                        found_text = True
                if found_text:
                    break
        ordered = [t for _, t in sorted(lines)]
        if region == "item_name":              # one name: a double (shadow) read is not two names
            ordered = list(dict.fromkeys(ordered))
        if region in _WORDS_ONLY:              # background specks read as ",, )" or ".eel |. .rrie.:"
            ordered = [t for t in ordered if _mostly_letters(t, _WORDS_ONLY[region])]
        return ordered
