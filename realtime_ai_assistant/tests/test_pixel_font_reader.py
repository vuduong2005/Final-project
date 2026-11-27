"""Tests for core/pixel_font_reader.py with a tiny made-up font (no Minecraft files needed).

Run:  venv\\Scripts\\python.exe tests\\test_pixel_font_reader.py   (ROBOFLOW_API_KEY=x PYTHONUTF8=1)
One test reads the real game font if a Minecraft jar is found on this PC, otherwise it is skipped.
"""
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ROBOFLOW_API_KEY", "x")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from core import screen_text as st
from core.pixel_font_reader import (CELL, Font, PixelFontReader, font_from_atlas, load_font,
                                    render_bitmap)

SKIPPED = "skipped"          # a test returns this when it could not run here (see main)


def tiny_font() -> Font:
    """Ten letters with fixed, different shapes (3 to 5 cells wide, 8 rows tall)."""
    rng = np.random.default_rng(7)
    glyphs = {}
    for i, ch in enumerate("ABCDEFGHIJ"):
        width = 3 + i % 3
        while True:
            g = (rng.random((CELL, width)) > 0.45).astype(np.float32)
            g[:, 0] = np.maximum(g[:, 0], (np.arange(CELL) % 2 == 0))      # no blank first column
            g[:, -1] = np.maximum(g[:, -1], (np.arange(CELL) % 3 == 0))    # nor last column
            if g.sum() >= 12 and all(not np.array_equal(g, o) for o in glyphs.values()):
                break
        glyphs[ch] = g
    return Font(glyphs)


FONT = tiny_font()


def symbol_font() -> Font:
    """The tiny font plus a few symbols: '-' (1 row), '_' (2 rows), '<', and two made-up
    blocky symbols '#' and '@' (for a line made only of symbols)."""
    glyphs = dict(FONT.glyphs)
    dash = np.zeros((CELL, 3), np.float32)
    dash[4] = 1
    low = np.zeros((CELL, 4), np.float32)
    low[6:8] = 1
    arrow = np.zeros((CELL, 4), np.float32)
    for row, col in enumerate((3, 2, 1, 0, 1, 2, 3)):
        arrow[row, col] = 1
    glyphs.update({"-": dash, "_": low, "<": arrow})
    rng = np.random.default_rng(21)
    for ch in "#@":
        g = (rng.random((CELL, 5)) > 0.45).astype(np.float32)
        g[:, 0] = 1
        g[0, :] = 1
        glyphs[ch] = g
    return Font(glyphs)


SYM_FONT = symbol_font()


def bitmap_picture(bm, u=3, shade=255, bg=20, margin=3):
    """A ready-made 0/1 bitmap (one cell per font pixel) drawn like `picture`."""
    big = np.kron(bm, np.ones((u, u), np.float32))
    pad = margin * u
    out = np.full((big.shape[0] + 2 * pad, big.shape[1] + 2 * pad, 3), bg, np.uint8)
    out[pad:pad + big.shape[0], pad:pad + big.shape[1]][big > 0] = shade
    return Image.fromarray(out)


def gap(n):
    return np.zeros((CELL, n), np.float32)


def picture(text, u, shade=255, bg=20, margin=3, width=None, font=None):
    """The text drawn with u pixels per font pixel, light on a dark flat background.
    `shade` is a grey level or an (r, g, b) colour; `width` makes the picture that many pixels
    wide (a wide area with a short line in it)."""
    return picture_parts([(text, shade)], u, bg, margin, width, font)


def picture_parts(parts, u, bg=20, margin=3, width=None, font=None):
    """Like `picture`, but the line is made of parts with their own colour: [(text, shade)]."""
    font = font or FONT
    bms = [(render_bitmap(font, t), s) for t, s in parts]
    total = sum(b.shape[1] for b, _ in bms)
    pad = margin * u
    w = max(width or 0, total * u + 2 * pad)
    out = np.full((CELL * u + 2 * pad, w, 3), bg, np.uint8)
    x = pad
    for bm, shade in bms:
        big = np.kron(bm, np.ones((u, u), np.float32))
        out[pad:pad + big.shape[0], x:x + big.shape[1]][big > 0] = shade
        x += big.shape[1]
    return Image.fromarray(out)


def shrunk_picture(text, u_draw, u_target, offset):
    """Drawn with a whole number of pixels per font pixel, then shrunk (like the app's 720 px
    picture) so one font pixel becomes about u_target pixels, a fraction. `offset` moves the
    text by a few pixels first, so it starts at a different place inside a picture pixel."""
    bm = render_bitmap(FONT, text)
    big = np.kron(bm, np.ones((u_draw, u_draw), np.float32))
    pad = 4 * u_draw
    out = np.full((big.shape[0] + 2 * pad + offset, big.shape[1] + 2 * pad + offset, 3), 20,
                  np.uint8)
    out[pad + offset:pad + offset + big.shape[0],
        pad + offset:pad + offset + big.shape[1]][big > 0] = 255
    f = u_target / u_draw
    size = (round(out.shape[1] * f), round(out.shape[0] * f))
    return Image.fromarray(cv2.resize(out, size, interpolation=cv2.INTER_AREA))


def test_atlas_gives_glyph_widths():
    atlas = np.zeros((128, 128, 4), np.uint8)
    # code 65 ('A') is row 4, column 1: three columns of ink
    atlas[4 * 8:5 * 8, 8:8 + 3, 3] = 255
    atlas[4 * 8, 8:8 + 3, :3] = 255
    font = font_from_atlas(Image.fromarray(atlas))
    assert list(font.glyphs) == ["A"] and font.glyphs["A"].shape == (CELL, 3)
    try:
        font_from_atlas(Image.new("RGBA", (16, 16)))
        raise AssertionError("a too-small atlas must be rejected")
    except ValueError:
        pass


def test_reads_text_at_several_whole_scales():
    for u in (2, 3, 4, 6):
        reader = PixelFontReader(FONT, u)
        for text in ("ABC", "HGF DE", "JIHA"):
            assert reader.read("x", picture(text, u)) == [text], (u, text)


def test_reads_each_line_of_several_lines():
    u = 3
    rows = [render_bitmap(FONT, t) for t in ("ABC", "DEF GH")]
    width = max(r.shape[1] for r in rows)
    sheet = np.zeros((CELL * 3 + 2 * 2, width), np.float32)          # two lines, two blank rows
    sheet[0:CELL, :rows[0].shape[1]] = rows[0]
    sheet[CELL + 2:2 * CELL + 2, :rows[1].shape[1]] = rows[1]
    big = np.kron(sheet, np.ones((u, u), np.float32))
    img = np.full((big.shape[0] + 12 * u, big.shape[1] + 12 * u, 3), 20, np.uint8)
    img[6 * u:6 * u + big.shape[0], 6 * u:6 * u + big.shape[1]][big > 0] = 255
    assert PixelFontReader(FONT, u).read("x", Image.fromarray(img)) == ["ABC", "DEF GH"]


def test_faded_grey_text_is_read():
    # subtitles fade to dim grey: the same letters at a third of the brightness
    reader = PixelFontReader(FONT, 3)
    assert reader.read("x", picture("ABC DE", 3, shade=110, bg=15)) == ["ABC DE"]


def test_blank_and_noise_give_nothing():
    reader = PixelFontReader(FONT, 3)
    assert reader.read("x", Image.new("RGB", (200, 40), (20, 20, 20))) == []
    assert reader.read("x", Image.new("RGB", (200, 40), (255, 255, 255))) == []
    noise = np.random.default_rng(3).integers(0, 255, (40, 200, 3)).astype(np.uint8)
    assert reader.read("x", Image.fromarray(noise)) == []
    # coloured text-like pixels (green leaves) are not text
    assert reader.read("x", Image.new("RGB", (200, 40), (30, 200, 40))) == []


def test_without_a_scale_or_with_a_bad_one_it_reads_nothing():
    img = picture("ABC", 3)
    assert PixelFontReader(FONT).read("x", img) == []
    reader = PixelFontReader(FONT, 3)
    reader._refused_logged.update({"0", "-2"})      # (their warnings are tested elsewhere)
    reader.set_pixels_per_unit(0)
    assert reader.read("x", img) == []
    reader.set_pixels_per_unit(-2)
    assert reader.read("x", img) == []
    assert PixelFontReader(FONT, 3).read("x", Image.new("RGB", (2, 2))) == []     # tiny crop


def test_strange_scales_are_refused_without_errors():
    # inf used to be accepted and then fail on every picture; a tiny scale would blow the crop
    # up to a huge array (0.01 -> about 9.7 GB). All of these must simply read nothing.
    img = picture("ABC", 3)
    logging.getLogger("core.pixel_font_reader").disabled = True     # the warnings are expected
    try:
        check_strange_scales(img)
    finally:
        logging.getLogger("core.pixel_font_reader").disabled = False


def check_strange_scales(img):
    for bad in (float("inf"), float("-inf"), float("nan"), 0.01, 0.5, 1e9, -1, 17, None, "x"):
        reader = PixelFontReader(FONT, 3)
        reader.set_pixels_per_unit(bad)
        assert reader.u is None, bad
        assert reader.read("x", img) == [], bad
        assert PixelFontReader(FONT, bad).read("x", img) == [], bad
        reader = PixelFontReader(FONT, 3)
        reader.u = bad                              # even when set behind the reader's back
        assert reader.read("x", img) == [], bad
    # a normal scale still works, and the edges of the allowed range are kept
    assert PixelFontReader(FONT, 3.0).read("x", img) == ["ABC"]
    assert PixelFontReader(FONT, 1.0).u == 1.0 and PixelFontReader(FONT, 16.0).u == 16.0
    assert PixelFontReader(FONT, 16).read("x", picture("AB", 16)) == ["AB"]
    # a font with no glyphs at all reads nothing (and does not fail)
    assert PixelFontReader(Font({}), 3).read("x", img) == []


def test_stray_symbols_at_the_line_ends_are_dropped_arrows_are_kept():
    tidy = PixelFontReader._tidy
    assert tidy("@, < Player hurts") == "< Player hurts"
    assert tidy("'* < Footsteps") == "< Footsteps"
    assert tidy("^ Footsteps >") == "Footsteps >"
    assert tidy("Footsteps >") == "Footsteps >"
    assert tidy("Footsteps , .") == "Footsteps"
    assert tidy("Diamond Sword") == "Diamond Sword"
    # a symbol far away from the text (the decoder writes a wide gap as two spaces) is a speck
    assert tidy("-  < Player hurts") == "< Player hurts"
    assert tidy("Dirt  -") == "Dirt"
    assert tidy("#  Cow moos") == "Cow moos"
    assert tidy("<  Footsteps") == "< Footsteps"           # the arrow stays; the gap becomes one


def test_real_symbols_in_text_are_kept():
    tidy = PixelFontReader._tidy
    assert tidy("- 5") == "- 5"
    assert tidy("<Steve> :)") == "<Steve> :)"
    assert tidy("!!! ... ???") == "!!! ... ???"          # nothing but symbols: left alone
    assert tidy("@@") == "@@"                            # never turned into an empty line
    assert tidy("Run!") == "Run!"
    assert tidy("ok ?") == "ok ?"
    assert tidy("") == ""
    assert tidy("* Steve waves") == "* Steve waves"       # an emote line
    assert tidy("50 %") == "50 %"
    assert tidy("'* Steve") == "Steve"                    # but "'*" together is a speck


def test_pixels_per_unit_from_scale_and_game_size():
    assert st.pixels_per_unit(1280, 720) == 3.0                    # Auto scale 3 at 1280x720
    assert st.pixels_per_unit(1280, 720, gui_scale=2) == 2.0
    assert st.pixels_per_unit(1280, 720, gui_scale=9) == 3.0       # capped to what fits
    # a 2560x1600 game (scale 6) shown in a 1152x720 picture: 6 * 720 / 1600
    assert abs(st.pixels_per_unit(1152, 720, game_size=(2560, 1600)) - 2.7) < 1e-9
    try:
        st.pixels_per_unit(0, 720)
        raise AssertionError("a zero size must be rejected")
    except ValueError:
        pass


def test_screen_text_reader_hands_the_scale_to_the_reader_and_gets_facts():
    u = 3
    reader = PixelFontReader(FONT)                                  # no scale yet
    screen = st.ScreenTextReader(reader, gui_scale=3, now=lambda: 1000.0)
    img = Image.new("RGB", (1280, 720), (20, 20, 20))
    l, t, r, b = st.region_box("item_name", 1280, 720)
    text = picture("ABC", u, margin=2)
    img.paste(text, (l + (r - l - text.width) // 2, t + 2))        # the game centres the name
    facts = screen.process(img)
    assert reader.u == 3.0
    assert ("held_item", "ABC") in [(f.kind, f.text) for f in facts], facts


def test_item_name_box_ignores_chat_lines_that_reach_into_it():
    # Chat lines start at the left screen edge and can run through the item-name box (a long
    # line crosses all of it). Only the centred, edge-free line is the held item name.
    reader = PixelFontReader(FONT)
    reader.set_pixels_per_unit(3)
    w, h = 600, 60

    def crop_with(text, x):
        img = Image.new("RGB", (w, h), (20, 20, 20))
        pic = picture(text, 3, margin=2)
        img.paste(pic, ((w - pic.width) // 2 if x is None else x, 10))
        return img

    assert reader.read("item_name", crop_with("ABC", None)) == ["ABC"]          # centred: kept
    assert reader.read("item_name", crop_with("ABC", 5)) == []                  # chat, left part
    assert reader.read("item_name", crop_with("ABC", -6)) == []                 # cut at the edge
    long_line = "ABC " * 40                                                      # crosses the box
    assert reader.read("item_name", crop_with(long_line, 0)) == []
    assert reader.read("chat", crop_with("ABC", 5)) == ["ABC"]                  # chat box: kept


def test_load_font_without_a_game_file_gives_none():
    assert load_font(Path("no/such/minecraft.jar")) is None


def test_reads_a_fractional_scale_on_a_shrunk_picture():
    # The app's picture is shrunk to 720 px high, so one font pixel is about 2.75 picture
    # pixels, not a whole number. Drawn at 6 (and 11) pixels, shrunk with INTER_AREA like the
    # app, at every starting offset inside one font pixel. With this tiny font every one of
    # these reads correctly (checked at 2.5, 2.75 and 3.5), so the test is not luck-based.
    for u_draw in (6, 11):
        for u_target in (2.75, 2.5):
            reader = PixelFontReader(FONT, u_target)
            for text in ("ABC", "HGF DE", "JIHA"):
                for offset in range(u_draw):
                    img = shrunk_picture(text, u_draw, u_target, offset)
                    assert reader.read("x", img) == [text], (u_draw, u_target, text, offset)


def test_short_line_in_a_wide_area_is_read():
    # Chat is about 880 px wide. A short line was dropped because the dark panel around it
    # decided the line's brightness.
    for u in (3, 2):
        reader = PixelFontReader(FONT, u)
        for text in ("AB", "C", "JI A"):
            assert reader.read("x", picture(text, u, width=883)) == [text], (u, text)
        assert reader.read("x", picture("AB", u, shade=150, width=883)) == ["AB"], u   # faded


def test_coloured_chat_text_is_read():
    yellow, green, gold, aqua = (255, 255, 85), (85, 255, 85), (255, 170, 0), (85, 255, 255)
    for u in (3, 2):
        reader = PixelFontReader(FONT, u)
        for colour in (yellow, green, gold, aqua):
            assert reader.read("x", picture("ABC DE", u, shade=colour)) == ["ABC DE"], (u, colour)
        # an advancement line: white text with the advancement's name in green
        line = picture_parts([("ABC DE ", 255), ("FGH", green)], u, width=600)
        assert reader.read("x", line) == ["ABC DE FGH"], u
    # leaves, grass, dirt and sky colours drawn in the same letter shapes are not text
    reader = PixelFontReader(FONT, 3)
    for colour in ((60, 120, 30), (95, 159, 53), (134, 96, 67), (120, 167, 255), (63, 118, 228)):
        assert reader.read("x", picture("ABC DE", 3, shade=colour)) == [], colour


def big_random_font(seed=11) -> Font:
    """A made-up font as big as the real one (94 glyphs, 1 to 6 cells wide), for speed tests:
    the 10-letter tiny font would make even slow code look fast."""
    rng = np.random.default_rng(seed)
    glyphs = {}
    for i, code in enumerate(range(33, 127)):
        g = (rng.random((CELL, 1 + i % 6)) > 0.5).astype(np.float32)
        g[1:7, 0] = 1                               # keep every glyph different and non-empty
        g[0, -1] = i % 2
        glyphs[chr(code)] = g
    return Font(glyphs)


def test_strange_pictures_are_read_fast():
    # Stripes and text-like random patterns in a chat-sized crop at the app's real scale
    # used to take 8 s. The bound here is generous so the test never fails on a slow PC.
    font = big_random_font()
    u, h, w = 501 / 182.0, 276, 883
    rng = np.random.default_rng(1)
    cells = rng.random((int(h / u) + 1, int(w / u) + 1)) > 0.55
    cells[np.arange(cells.shape[0]) % 10 >= 8] = False      # 8 lit rows, 2 empty: like lines
    bands = cv2.resize(cells.astype(np.uint8) * 230, (w, h), interpolation=cv2.INTER_NEAREST)
    stripes = np.zeros((h, w), np.uint8)
    stripes[(np.arange(h) / u).astype(int) % 2 == 0] = 200
    grey_blobs = cv2.resize((rng.random((h // 6, w // 6)) > 0.5).astype(np.uint8) * 180,
                            (w, h), interpolation=cv2.INTER_NEAREST)
    reader = PixelFontReader(font, u)
    for name, grey in (("bands", bands), ("stripes", stripes), ("blobs", grey_blobs)):
        img = Image.fromarray(np.dstack([grey] * 3))
        t = time.perf_counter()
        out = reader.read("chat", img)
        took = time.perf_counter() - t
        assert isinstance(out, list) and took < 3.0, (name, took)


def test_work_per_read_is_capped():
    u = 3
    rows = [render_bitmap(FONT, t) for t in ("ABC", "DEF GH")]
    width = max(r.shape[1] for r in rows)
    sheet = np.zeros((CELL * 3 + 2 * 2, width), np.float32)
    sheet[0:CELL, :rows[0].shape[1]] = rows[0]
    sheet[CELL + 2:2 * CELL + 2, :rows[1].shape[1]] = rows[1]
    big = np.kron(sheet, np.ones((u, u), np.float32))
    img = np.full((big.shape[0] + 12 * u, big.shape[1] + 12 * u, 3), 20, np.uint8)
    img[6 * u:6 * u + big.shape[0], 6 * u:6 * u + big.shape[1]][big > 0] = 255
    img = Image.fromarray(img)
    assert PixelFontReader(FONT, u, max_bands=1).read("x", img) == ["ABC"]   # stops after one
    assert PixelFontReader(FONT, u, time_budget=0.0).read("x", img) == []    # out of time
    assert PixelFontReader(FONT, u).read("x", img) == ["ABC", "DEF GH"]


def test_a_reader_bug_is_raised_and_the_crop_is_tried_again():
    # "Nothing to read" gives []. A real bug must come out of read(), so ScreenTextReader logs
    # it (rarely) and does NOT remember the crop as empty (which could make a death screen or
    # toast count as gone and be announced again).
    reader = PixelFontReader(FONT, 3)
    calls = []

    def broken(mask, u):
        calls.append(1)
        raise RuntimeError("bug inside the reader")

    reader._units = broken
    try:
        reader.read("x", picture("ABC", 3))
        raise AssertionError("the error must not be hidden")
    except RuntimeError:
        pass
    screen = st.ScreenTextReader(reader, gui_scale=3, now=lambda: 1000.0)
    img = Image.new("RGB", (1280, 720), (20, 20, 20))
    l, t, r, b = st.region_box("toast", 1280, 720)
    img.paste(picture("ABC", 3, margin=2), (l + 4, t + 2))
    quiet = logging.getLogger(st.__name__)
    quiet.disabled = True                    # the (expected) error log would clutter the output
    try:
        assert screen.process(img) == []                   # no crash
        n = len(calls)
        assert n > 0
        screen.process(img)                                # the same picture is read again
        assert len(calls) > n
    finally:
        quiet.disabled = False
    assert "toast" not in screen._empty_since              # not taken as "the toast is gone"


def test_decoder_writes_two_spaces_for_a_wide_gap():
    # `_tidy` can only tell a far-away speck from a real word if the decoder marks wide gaps.
    # (render_bitmap ends every glyph with one blank column, so gap(n) is an n-unit gap.)
    reader = PixelFontReader(FONT, 3)
    for n, want in ((3, "A B"), (4, "A B"), (6, "A B"), (7, "A  B"), (20, "A  B")):
        seg = np.hstack([render_bitmap(FONT, "A"), gap(n), render_bitmap(FONT, "B")])
        assert reader._decode(seg)[1] == want, (n, reader._decode(seg)[1])


def test_symbol_far_from_the_text_is_dropped_but_a_far_arrow_is_kept():
    reader = PixelFontReader(SYM_FONT, 3)
    word, dash, arrow = (render_bitmap(SYM_FONT, t) for t in ("ABC", "-", "<"))
    # a '-' about 80 units to the right of a word is a speck of background ...
    far = bitmap_picture(np.hstack([word, gap(80), dash]))
    assert reader.read("x", far) == ["ABC"]
    # ... but one normal space away it is real text and stays
    near = bitmap_picture(np.hstack([word, gap(4), dash]))
    assert reader.read("x", near) == ["ABC -"]
    # the subtitle arrow sits at the panel's edge, far from the word: it must stay
    left = bitmap_picture(np.hstack([arrow, gap(80), word]))
    assert reader.read("x", left) == ["< ABC"]


def test_noisy_line_of_only_symbols_is_dropped():
    reader = PixelFontReader(SYM_FONT, 3)
    clean = render_bitmap(SYM_FONT, "#@# @#@")
    assert reader.read("x", bitmap_picture(clean)) == ["#@# @#@"]     # crisp symbols are kept
    noisy = clean.copy()
    flip = np.random.default_rng(0).random(noisy.shape) < 0.15     # 15 % of the cells wrong
    noisy[flip] = 1 - noisy[flip]
    # explained well enough for a normal line (under 0.35 per cell), not for symbols only
    assert reader.read("x", bitmap_picture(noisy)) == []


def test_one_and_two_row_stripes_are_not_lines():
    reader = PixelFontReader(SYM_FONT, 3)
    assert reader.read("x", bitmap_picture(render_bitmap(SYM_FONT, "- - - - -"))) == []
    assert reader.read("x", bitmap_picture(render_bitmap(SYM_FONT, "_ _ _ _"))) == []
    assert reader.read("x", bitmap_picture(render_bitmap(SYM_FONT, "AB - C"))) == ["AB - C"]


def test_dim_short_glow_in_a_wide_area_is_not_a_line():
    # The short-line fallback (finding 2) needs the lit pixels to be really bright: a dim
    # smudge on the dark panel is background. A faded but clear line (150) is still read.
    reader = PixelFontReader(FONT, 3)
    # one letter: less than 1 % of the span, so only the fallback can find it
    assert reader.read("x", picture("C", 3, shade=100, width=883)) == []
    assert reader.read("x", picture("C", 3, shade=150, width=883)) == ["C"]


def test_textured_colour_near_a_chat_colour_is_not_text():
    # A noisy, strongly green texture (like leaves in sunlight) drawn in letter shapes on a
    # noisy dark background. Its colour shape (about 45, 255, 45) is between the chat-colour
    # levels, 40+ away from green 55FF55 / dark green 00AA00 in red and blue: not text.
    # Flat fills do not test this; every pixel here has its own colour.
    rng = np.random.default_rng(4)
    bm = np.kron(render_bitmap(FONT, "ABC DE"), np.ones((3, 3), np.float32))
    h, w = bm.shape[0] + 18, bm.shape[1] + 18
    img = rng.integers(10, 40, (h, w, 3)).astype(np.int16)               # tiled dark noise
    leaf = np.array([45, 250, 45]) + rng.integers(-5, 6, (h, w, 3))
    inside = np.zeros((h, w), bool)
    inside[9:9 + bm.shape[0], 9:9 + bm.shape[1]] = bm > 0
    img[inside] = leaf[inside]
    img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    assert PixelFontReader(FONT, 3).read("x", img) == []
    # the same letters in real chat green are read
    assert PixelFontReader(FONT, 3).read("x", picture("ABC DE", 3, shade=(85, 255, 85))) == \
        ["ABC DE"]


def test_refused_and_small_scales_are_logged_once():
    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record)

    lg = logging.getLogger("core.pixel_font_reader")
    handler, old_level = Keep(), lg.level
    lg.addHandler(handler)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    try:
        reader = PixelFontReader(FONT)
        for _ in range(5):                       # a 4K window at GUI scale 2 shrunk to 720 px
            reader.set_pixels_per_unit(0.67)
        warnings = [r for r in records if r.levelno == logging.WARNING]
        assert len(warnings) == 1, records
        msg = warnings[0].getMessage()
        assert "0.67" in msg and "below 1.0" in msg and "GUI scale" in msg, msg
        reader.set_pixels_per_unit(float("nan"))
        reader.set_pixels_per_unit(float("nan"))
        reader.set_pixels_per_unit(0.67)
        assert len([r for r in records if r.levelno == logging.WARNING]) == 2
        for _ in range(3):
            reader.set_pixels_per_unit(1.5)      # accepted, but small
        infos = [r for r in records if r.levelno == logging.INFO]
        assert len(infos) == 1 and "poor" in infos[0].getMessage(), records
        n = len(records)
        reader.set_pixels_per_unit(3.0)          # a normal scale: nothing to say
        reader.set_pixels_per_unit(None)         # "no scale yet" is not an error either
        assert len(records) == n
    finally:
        lg.removeHandler(handler)
        lg.setLevel(old_level)
        lg.propagate = True


def test_scale_changed_during_a_read_does_not_change_that_read():
    # ScreenTextReader may set a new scale (from another thread) while a read is running. The
    # read must keep the scale it started with. Here the change happens inside the first step.
    reader = PixelFontReader(FONT, 3)
    first_step = reader._pixel_maps

    def change_scale_midway(rgb):
        reader.u = 5.0
        return first_step(rgb)

    reader._pixel_maps = change_scale_midway
    assert reader.read("x", picture("HGF DE", 3)) == ["HGF DE"]
    assert reader.u == 5.0                       # the new scale is kept for the next read


def test_real_game_font_if_installed():
    font = load_font()
    if font is None:
        print("     (skipped: no Minecraft jar found on this PC)")
        return SKIPPED
    assert len(font.glyphs) >= 90 and font.glyphs["i"].shape[1] == 1
    for u in (2, 3, 4, 6):
        reader = PixelFontReader(font, u)
        for text in ("Dirt", "Diamond Sword", "Footsteps >", "< Zombie groans"):
            bm = render_bitmap(font, text)
            big = np.kron(bm, np.ones((u, u), np.float32))
            img = np.full((big.shape[0] + 8 * u, big.shape[1] + 8 * u, 3), 20, np.uint8)
            img[4 * u:4 * u + big.shape[0], 4 * u:4 * u + big.shape[1]][big > 0] = 255
            assert reader.read("x", Image.fromarray(img)) == [text], (u, text)


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            if fn() == SKIPPED:                      # did not run here: not counted as passed
                skipped += 1
                print(f"SKIP {name}")
                continue
            print(f"ok   {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    ran = len(tests) - skipped
    note = f", {skipped} skipped" if skipped else ""
    print(f"\n{'ALL OK' if not failed else 'SOME CHECKS FAILED'} ({ran - failed} of {ran} tests passed{note})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
