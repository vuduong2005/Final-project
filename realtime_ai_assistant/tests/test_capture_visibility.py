r"""Checks core/capture_visibility.py: Maria's windows show in the player's screenshots, but are taken out
while she copies the screen herself. Windows is asked about real (own, briefly shown) windows; no
picture of the screen is taken.

Run from the realtime_ai_assistant folder:
    venv\Scripts\python.exe tests\test_capture_visibility.py
"""
import ctypes
import os
import sys
import threading
import time
import tkinter as tk
from ctypes import wintypes
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("ROBOFLOW_API_KEY", "test-key-not-real")

from core import capture_visibility as cv
from ui import win_focus

HIDDEN = cv.WDA_EXCLUDEFROMCAPTURE


def affinity(hwnd) -> int:
    value = wintypes.DWORD(999)
    user32 = ctypes.WinDLL("user32")
    user32.GetWindowDisplayAffinity.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    assert user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(value)), "Windows would not say"
    return value.value


def with_window(check):
    root = tk.Tk()
    try:
        root.withdraw()
        window = tk.Toplevel(root)
        window.geometry("120x80+0+0")
        win_focus.start_hidden(window)
        check(window, win_focus.handle(window))
    finally:
        cv._windows.clear()
        root.destroy()


def test_a_maria_window_shows_in_the_players_screenshots_but_not_in_her_own_grab():
    def check(window, hwnd):
        assert affinity(hwnd) == cv.WDA_NONE
        seen = []

        def grab():                                    # the vision thread, while the window thread is busy
            with cv.hidden_for_grab():
                seen.append(affinity(hwnd))

        worker = threading.Thread(target=grab)
        worker.start()
        worker.join(5)
        assert not worker.is_alive() and seen == [HIDDEN]
        assert affinity(hwnd) == cv.WDA_NONE

    with_window(check)


def test_it_comes_back_even_when_the_grab_fails():
    def check(window, hwnd):
        try:
            with cv.hidden_for_grab():
                raise OSError("grab failed")
        except OSError:
            pass
        assert affinity(hwnd) == cv.WDA_NONE

    with_window(check)


def test_a_window_that_must_stay_out_of_screenshots_stays_out():
    def check(window, hwnd):
        assert cv.register(hwnd, show=False) and affinity(hwnd) == HIDDEN
        with cv.hidden_for_grab():
            assert affinity(hwnd) == HIDDEN
        assert affinity(hwnd) == HIDDEN

    with_window(check)


def settle(window, seconds=0.4):
    end = time.time() + seconds
    while time.time() < end:
        window.update()
        time.sleep(0.02)


def test_a_hidden_choice_still_holds_after_closing_and_opening_the_window():
    def check(window, hwnd):
        cv.register(hwnd, show=False)
        for _ in range(2):
            win_focus.show(window)
            settle(window)
            assert affinity(hwnd) == HIDDEN, "it came back into screenshots"
            win_focus.hide(window)
            settle(window)

    with_window(check)


def test_the_one_switch_hides_every_window_once_shown():
    def check(window, hwnd):
        win_focus.show(window)
        settle(window)
        assert affinity(hwnd) == HIDDEN
        win_focus.hide(window)

    with mock.patch.object(cv, "SHOW_IN_SCREENSHOTS", False):
        with_window(check)


def test_an_opened_window_is_in_the_players_screenshots():
    def check(window, hwnd):
        win_focus.show(window)
        settle(window)
        assert affinity(hwnd) == cv.WDA_NONE
        with cv.hidden_for_grab():
            assert affinity(hwnd) == HIDDEN
        assert affinity(hwnd) == cv.WDA_NONE
        win_focus.hide(window)

    with_window(check)


def test_a_window_windows_will_not_switch_is_painted_out_of_her_copy():
    def check(window, hwnd):
        win_focus.show(window)
        settle(window)
        rect = wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(wintypes.HANDLE(hwnd), ctypes.byref(rect))
        with mock.patch.object(cv, "_apply", lambda h, visible: False):      # the avatar's case (error 8)
            with cv.hidden_for_grab() as grab:
                picture = grab.paint_out(Image.new("RGB", (800, 600), (255, 255, 255)), 0, 0)
        inside = ((rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2)
        assert picture.getpixel(inside) == (0, 0, 0), "the window was not painted out"
        assert picture.getpixel((700, 500)) == (255, 255, 255)
        assert hwnd in cv._windows                                           # not forgotten
        win_focus.hide(window)
        with mock.patch.object(cv, "_apply", lambda h, visible: False):
            with cv.hidden_for_grab() as grab:
                clean = grab.paint_out(Image.new("RGB", (800, 600), (255, 255, 255)), 0, 0)
        assert clean.getpixel(inside) == (255, 255, 255)                     # a hidden window is not painted

    with_window(check)


def test_a_closed_window_is_forgotten():
    cv._windows.clear()
    cv._windows[0x7FFFFFF1] = True                     # no such window
    with cv.hidden_for_grab():
        pass
    assert cv._windows == {}


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except BaseException as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{'ALL OK' if not failed else 'SOME CHECKS FAILED'} ({len(tests) - failed} of {len(tests)} tests passed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
