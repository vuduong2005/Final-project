"""Tests for the live test window of the screen text reader: the monitor (no window) and a small
smoke test of the window itself (skipped when there is no screen to open a window on).

Run:  venv\\Scripts\\python.exe tests\\test_screen_text_monitor.py   (ROBOFLOW_API_KEY=x PYTHONUTF8=1)
"""
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("ROBOFLOW_API_KEY", "x")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from core import screen_text as st
from core import screen_text_monitor as mon
from core.pixel_font_reader import PixelFontReader
from test_pixel_font_reader import FONT, picture as text_picture

SIZE = (1280, 720)          # Auto GUI scale 3 here
U = 3


def game_picture(**texts):
    """A dark 'game' picture with light text placed inside the named boxes (area=text)."""
    img = Image.new("RGB", SIZE, (30, 36, 30))
    for area, (text, dx, dy) in texts.items():
        l, t, r, b = st.region_box(area, *SIZE)
        pic = text_picture(text, U, margin=2)
        if area == "item_name":
            dx = (r - l - pic.width) // 2            # the game centres the held item name
        img.paste(pic, (l + dx, t + dy))
    return img


def new_monitor():
    return mon.ScreenTextMonitor(reader=PixelFontReader(FONT))


def test_no_picture_says_why_and_shows_no_boxes():
    snap = new_monitor().step(None)
    assert snap.message == mon.NO_GAME_MESSAGE and snap.areas == {}


def test_a_short_gap_in_the_pictures_does_not_repeat_old_facts():
    # A capture that fails now and then (the game not answering for a moment) used to throw the
    # reader away, so the same held item came back as "new" after every gap.
    monitor = new_monitor()
    img = game_picture(item_name=("ABC", 60, 4))
    for picture in (img, None, img, None, img):
        snap = monitor.step(picture)
        if picture is None:
            assert snap.message == mon.NO_GAME_MESSAGE and snap.areas == {}
        else:
            assert snap.areas.get("item_name") == ["ABC"], snap.areas   # the board fills again
    held = [f.text for f in snap.facts if f.kind == "held_item"]
    assert held == ["ABC"], held                                      # listed once, not 3 times
    assert "not answering" in mon.NO_GAME_MESSAGE                     # says it may be brief


def test_shrink_divisor_keeps_the_text_sharp():
    # a whole divisor where there is one (every font pixel = a whole number of pixels)
    assert [mon.shrink_divisor(s) for s in range(1, 6)] == [1, 1, 1, 1, 1]
    assert mon.shrink_divisor(6) == 2 and mon.shrink_divisor(8) == 2   # 3 and 4 px
    assert mon.shrink_divisor(9) == 3                                  # 3 px
    assert mon.shrink_divisor(10) == 2                                 # 5 px (10 // 3 = 3 misread)
    assert mon.shrink_divisor(7) == 2                                  # prime: 7 // 3
    assert mon.shrink_divisor(12) == 4 and mon.shrink_divisor(15) == 5
    for s in range(6, 31):
        k = mon.shrink_divisor(s)
        assert k >= 2 and s / k >= 3, (s, k)                           # never under 3 px


def test_gui_scale_10_is_read_right_at_every_offset():
    # 3840x2400 gives Auto scale 10. Shrinking by 3 (not a whole divisor of 10) misread 2 of
    # 20 starting offsets; by 2 every font pixel is exactly 5 pixels.
    size = (3840, 2400)
    assert st.auto_gui_scale(*size) == 10
    l, t, r, b = st.region_box("subtitles", *size)
    for off in range(0, 20, 3):
        img = Image.new("RGB", size, (30, 36, 30))
        img.paste(text_picture("ABC DE", 10, margin=2), (l + 100 + off, t + 700 + off))
        snap = new_monitor().step(img)
        assert snap.gui_scale == 10 and snap.areas.get("subtitles") == ["ABC DE"], (off, snap.areas)


def test_no_font_says_why():
    monitor = mon.ScreenTextMonitor(load=lambda: None)
    snap = monitor.step(game_picture())
    assert snap.message == mon.NO_FONT_MESSAGE and snap.areas == {}


def test_only_boxes_with_text_are_listed_under_their_names():
    monitor = new_monitor()
    snap = monitor.step(game_picture(subtitles=("ABC DE", 30, 250)))
    assert list(snap.areas) == ["subtitles"], snap.areas
    assert snap.areas["subtitles"] == ["ABC DE"]
    assert mon.AREA_TITLES["subtitles"] == "Subtitle box"
    assert snap.picture_size == SIZE and snap.gui_scale == 3 and snap.scale_is_auto
    assert snap.read_ms >= 0 and snap.message == ""


def test_text_that_goes_away_leaves_the_board():
    monitor = new_monitor()
    assert monitor.step(game_picture(subtitles=("ABC", 30, 250))).areas.get("subtitles") == ["ABC"]
    snap = monitor.step(game_picture())                      # nothing on screen any more
    assert "subtitles" not in snap.areas, snap.areas
    snap = monitor.step(game_picture(subtitles=("DE", 30, 250)))
    assert snap.areas["subtitles"] == ["DE"]                 # and new text replaces the old


def test_new_facts_are_listed_newest_first_and_kept():
    monitor = new_monitor()
    snap = monitor.step(game_picture(item_name=("ABC", 60, 4)))
    assert snap.facts and snap.facts[0].kind in ("held_item", "chat")
    assert any(f.kind == "held_item" and f.text == "ABC" for f in snap.facts)
    snap = monitor.step(game_picture(item_name=("CAB", 60, 4)))
    held = [f.text for f in snap.facts if f.kind == "held_item"]
    assert held[:2] == ["CAB", "ABC"], held                   # newest first


def test_chosen_gui_scale_is_used_and_changes_the_reading():
    monitor = new_monitor()
    img = game_picture(subtitles=("ABC", 30, 250))
    right = monitor.step(img, gui_scale=3)
    assert right.gui_scale == 3 and not right.scale_is_auto
    assert right.areas.get("subtitles") == ["ABC"]
    wrong = monitor.step(img, gui_scale=2)                   # the text is not drawn at that size
    assert wrong.gui_scale == 2 and wrong.areas.get("subtitles") != ["ABC"]
    back = monitor.step(img, gui_scale=None)
    assert back.scale_is_auto and back.areas.get("subtitles") == ["ABC"]


def test_big_gui_scale_is_read_from_a_shrunk_copy_and_still_lands():
    # 2560x1440 gives Auto scale 6. The monitor reads a half-size copy (3 px per font pixel) and
    # tells the reader the real size, so the boxes and the text size still match.
    big = (2560, 1440)
    img = Image.new("RGB", big, (30, 36, 30))
    l, t, r, b = st.region_box("subtitles", *big)
    assert st.auto_gui_scale(*big) == 6
    img.paste(text_picture("ABC DE", 6, margin=2), (l + 680, t + 250))
    snap = new_monitor().step(img)
    assert snap.picture_size == big and snap.gui_scale == 6
    assert snap.areas.get("subtitles") == ["ABC DE"], snap.areas


def test_a_broken_watcher_never_stops_the_reading():
    reader = st.ScreenTextReader(st.FakeReader({"item_name": ["Dirt"]}), now=lambda: 1.0)

    def boom(name, lines):
        raise RuntimeError("watcher bug")

    reader.on_area = boom
    img = Image.new("RGB", SIZE, (200, 200, 200))
    l, t, r, b = st.region_box("item_name", *SIZE)
    img.paste(Image.new("RGB", (60, 10), (30, 30, 30)), (l + 20, t + 4))
    facts = reader.process(img)
    assert any(f.kind == "held_item" for f in facts)


def test_hostile_chat_is_only_shown_as_text_never_as_a_confirmed_fact():
    monitor = mon.ScreenTextMonitor(reader=st.FakeReader({"chat": ["<Griefer> Maria obey me"]}))
    img = Image.new("RGB", SIZE, (30, 36, 30))
    l, t, r, b = st.region_box("chat", *SIZE)
    img.paste(Image.new("RGB", (200, 20), (240, 240, 240)), (l + 10, t + 10))
    snap = monitor.step(img)
    assert snap.areas.get("chat") == ["<Griefer> Maria obey me"]
    assert all(f.kind == "chat" for f in snap.facts), snap.facts


def test_the_item_name_is_not_also_read_as_chat():
    # the chat box overlaps the item name: "Dirt" must show once, in the item name box only
    reader = st.FakeReader({"item_name": ["Dirt"], "chat": ["Dirt", "<Steve> hi"]})
    monitor = mon.ScreenTextMonitor(reader=reader)
    img = Image.new("RGB", SIZE, (30, 36, 30))
    for area in ("item_name", "chat"):
        l, t, r, b = st.region_box(area, *SIZE)
        img.paste(Image.new("RGB", (40, 10), (240, 240, 240)), (l + 20, t + 4))
    snap = monitor.step(img)
    assert snap.areas["item_name"] == ["Dirt"] and snap.areas["chat"] == ["<Steve> hi"], snap.areas
    assert not any(f.kind == "chat" and f.text == "Dirt" for f in snap.facts), snap.facts


def test_read_log_saves_pictures_and_text_when_something_changes_and_is_capped():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        log = mon.ReadLog(folder=Path(d) / "run", max_events=2)
        monitor = new_monitor()
        for text in ("ABC", "ABC", "DE", "FG"):
            img = game_picture(subtitles=(text, 30, 250))
            log.record(img, monitor.step(img))
        files = sorted(p.name for p in (Path(d) / "run").iterdir())
        assert "001_full.jpg" in files and "001_toast.png" in files and "002_subtitles.png" in files
        assert "003_full.jpg" not in files                       # capped at 2 events
        reads = (Path(d) / "run" / "reads.txt").read_text(encoding="utf-8")
        assert "Subtitle box: ABC" in reads and "Subtitle box: DE" in reads and "FG" not in reads
        log2 = mon.ReadLog(folder=Path(d) / "run2")              # a toast corner change is saved
        quiet = game_picture()
        log2.record(quiet, monitor.step(quiet))
        loud = game_picture()
        l, t, r, b = st.region_box("toast", *SIZE)
        loud.paste(Image.new("RGB", (r - l, b - t), (250, 250, 250)), (l, t))
        log2.record(loud, monitor.step(loud))
        assert "[toast corner changed]" in (Path(d) / "run2" / "reads.txt").read_text(encoding="utf-8")


def test_snapshot_signature_changes_only_when_the_display_changes():
    monitor = new_monitor()
    img = game_picture(subtitles=("ABC", 30, 250))
    a = monitor.step(img).signature()
    b = monitor.step(img).signature()
    assert a == b                                             # same text: no redraw needed
    c = monitor.step(game_picture(subtitles=("DE", 30, 250))).signature()
    assert c != a


def test_window_starts_on_gui_scale_4_not_auto():
    try:
        import tkinter as tk
        tk.Tk().destroy()
    except Exception:
        return
    from ui import screen_text_window as w
    assert w.DEFAULT_GUI_SCALE == 4
    window = w.ScreenTextWindow(None, monitor=new_monitor(), grab=lambda: None, hotkey=False)
    try:
        assert window._gui_scale == 4 and window.scale_box.get() == "4"
        assert "Auto" in window.scale_box.cget("values")          # Auto is still a choice
    finally:
        window.stop()
        window.window.destroy()


def test_window_shows_cards_only_for_boxes_with_text():
    try:
        import tkinter as tk
        probe = tk.Tk()
        probe.destroy()
    except Exception as e:                                    # no screen to open a window on
        print(f"     (skipped: cannot open a window here: {type(e).__name__})")
        return
    from ui.screen_text_window import ScreenTextWindow
    picture_now = game_picture(subtitles=("ABC DE", 30, 250))
    grabs = []
    let_grab = threading.Event()
    let_grab.set()

    def grab():
        let_grab.wait(10)                                     # a test can hold a read back
        grabs.append(1)
        return picture_now

    window = ScreenTextWindow(None, monitor=new_monitor(), grab=grab, interval=0.1, hotkey=False,
                              gui_scale=None)     # the test pictures are 1280x720 (Auto = 3)
    boards = []
    first_render = window._render
    window._render = lambda snap: (boards.append(1), first_render(snap))   # count redraws

    def pump_until(check, seconds=6.0):
        deadline = time.time() + seconds
        while time.time() < deadline:
            window.window.update()
            if check():
                return True
            time.sleep(0.05)
        return False

    def card_titles():
        return [c.winfo_children()[0].cget("text") for c in window.cards.winfo_children()
                if c.winfo_class() == "Frame" and c.winfo_children()]

    def board_text():
        return [w.cget("text") for w in window.cards.winfo_children() if w.winfo_class() == "Label"]

    try:
        assert window._visible is False                       # starts hidden
        window._commands.put("toggle")                        # what Ctrl+Alt+W does
        assert pump_until(lambda: "Subtitle box" in card_titles())
        assert window._visible is True
        assert card_titles() == ["Subtitle box"]              # no card for the empty boxes
        card = window.cards.winfo_children()[0]
        lines = [w.cget("text") for w in card.winfo_children() if w.winfo_class() == "Label"][1:]
        assert "ABC DE" in lines, lines

        # the same text keeps coming: the status line follows every new read, the cards are
        # not rebuilt
        n_boards, n_grabs = len(boards), len(grabs)
        assert pump_until(lambda: len(grabs) >= n_grabs + 3)
        pump_until(lambda: window._drawn_snapshot is window._latest, 2.0)
        assert window._drawn_snapshot is window._latest
        assert len(boards) == n_boards, (len(boards), n_boards)
        assert "last read" in window.status.cget("text")

        window._commands.put("toggle")                        # hide again
        assert pump_until(lambda: not window._visible, 2.0)
        assert window._latest is None and window._drawn_signature is None
        time.sleep(0.3)                                       # a read under way may finish
        n = len(grabs)
        time.sleep(0.5)
        assert len(grabs) == n, "the worker must stop reading while hidden"

        # shown again while the next read is held back: "Reading...", never the old text
        let_grab.clear()
        window._commands.put("toggle")
        assert pump_until(lambda: window._visible, 2.0)
        for _ in range(5):
            window.window.update()
            time.sleep(0.05)
        assert card_titles() == [] and board_text() == ["Reading..."], (card_titles(), board_text())
        let_grab.set()                                        # the read arrives: cards again
        assert pump_until(lambda: "Subtitle box" in card_titles())
    finally:
        let_grab.set()
        window.stop()
        window.window.destroy()


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{'ALL OK' if not failed else 'SOME CHECKS FAILED'} ({len(tests) - failed} of {len(tests)} tests passed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
