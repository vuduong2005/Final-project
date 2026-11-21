r"""Checks Maria's on-screen portrait: the loudness read from a voice file, the speaking state
and mood over time, the drawn frames (mouth opens with loudness, a different face for danger),
the mood passed along with each spoken line, and the focus-free chat / status windows.
The overlay window itself needs a real screen, so it is tried by hand with:
    venv\Scripts\python.exe ui\speaking_overlay.py

Run from the realtime_ai_assistant folder, either way:
    venv\Scripts\python.exe tests\test_speaking_overlay.py
    venv\Scripts\python.exe -m pytest tests                       (needs pytest installed)
"""
import math
import os
import struct
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("ROBOFLOW_API_KEY", "test-key-not-real")   # config refuses to load without one

from core import speech_state
from ui import maria_sprite as sprite
from ui.speaking_overlay import _to_premultiplied_bgra, compose

RATE = 22050


def write_wav(samples, channels=1, width=2):
    path = os.path.join(tempfile.mkdtemp(), "voice.wav")
    with wave.open(path, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(RATE)
        if width == 2:
            wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        else:
            wav.writeframes(bytes(samples))
    return path


def tone(seconds, amplitude):
    return [int(amplitude * math.sin(i * 0.3)) for i in range(int(RATE * seconds))]


def count(image, colour):
    return sum(1 for pixel in image.get_flattened_data() if pixel[:3] == colour[:3] and pixel[3] > 0)


# ---------------------------------------------------------------- loudness from the voice file

def test_envelope_follows_the_loudness():
    envelope = speech_state.envelope_from_wav(write_wav(tone(0.5, 20000) + [0] * (RATE // 2) + tone(0.5, 5000)))
    assert 44 <= len(envelope) <= 47                       # 1.5 s at 30 values per second
    loud, silent, soft = envelope[5], envelope[22], envelope[38]
    assert loud > 0.95 and silent == 0.0 and 0.2 < soft < loud
    assert all(0.0 <= value <= 1.0 for value in envelope)


def test_envelope_of_silence_and_bad_files():
    assert set(speech_state.envelope_from_wav(write_wav([0] * RATE))) == {0.0}
    assert speech_state.envelope_from_wav("no_such_file.wav") == []
    assert speech_state.envelope_from_wav(write_wav([128] * 1000, width=1)) == []     # not 16-bit


def test_stereo_is_measured_in_time_not_in_samples():
    mono = speech_state.envelope_from_wav(write_wav(tone(1.0, 9000)))
    stereo = speech_state.envelope_from_wav(write_wav([s for s in tone(1.0, 9000) for _ in (0, 1)], channels=2))
    assert len(stereo) == len(mono)


# ---------------------------------------------------------------- speaking state

def test_level_is_none_while_silent_and_tracks_the_line():
    speech_state.end()
    assert speech_state.level() is None
    speech_state.begin([0.1, 0.9, 0.4], step=0.1, now=100.0)
    assert speech_state.level(now=100.05) == 0.1
    assert speech_state.level(now=100.15) == 0.9
    assert speech_state.level(now=100.25) == 0.4
    assert speech_state.level(now=100.90) == 0.0           # past the end, still speaking until end()
    speech_state.end()
    assert speech_state.level(now=100.95) is None


def test_unknown_loudness_still_moves_the_mouth():
    speech_state.begin([], now=50.0)
    values = [speech_state.level(now=50.0 + i * 0.05) for i in range(20)]
    speech_state.end()
    assert all(0.0 <= v <= 1.0 for v in values) and max(values) - min(values) > 0.5


def test_mood_travels_with_the_line():
    speech_state.end()
    assert speech_state.mood() is None
    speech_state.begin([0.5])
    assert speech_state.mood() == "talk"                   # the default
    speech_state.begin([0.5], mood="alarm")
    assert speech_state.mood() == "alarm"
    speech_state.end()
    assert speech_state.mood() is None


# ---------------------------------------------------------------- the drawn portrait

FRAMES = sprite.build_frames()


def mouth(image):
    return count(image, sprite.MOUTH_IN) + count(image, sprite.TONGUE)


def eye_white(image):
    """White pixels in the band of the picture where her eyes are (the white top is far below it)."""
    band = image.crop((0, 24, sprite.CELLS, 37))
    return count(band, sprite.WHITE) + count(band, sprite.TOP)


def test_every_frame_is_drawn_and_is_the_right_shape():
    assert len(FRAMES) == 2 + sprite.TALK_STEPS + sprite.ALARM_STEPS + len(sprite.FACES) * sprite.FACE_STEPS
    for key, image in FRAMES.items():
        assert image.size == (sprite.CELLS, sprite.CELLS) and image.mode == "RGBA", key
        assert image.getpixel((0, 0))[3] == 0, key                         # empty corner above her head
        assert set(image.getchannel("A").get_flattened_data()) <= {0, 255}, key     # crisp edges, no half-clear pixels
        assert count(image, sprite.CARDIGAN) > 100 and count(image, sprite.HAIR) > 300, key


def test_talking_mouth_opens_with_loudness():
    sizes = [mouth(FRAMES[("talk", i)]) for i in range(sprite.TALK_STEPS)]
    assert sizes[0] == 0                                   # a closed smile
    assert sizes == sorted(sizes) and sizes[-1] > sizes[1] > 0


def test_the_three_moods_look_different():
    idle, blink = FRAMES[("idle", False)], FRAMES[("idle", True)]
    talk, alarm = FRAMES[("talk", 3)], FRAMES[("alarm", 1)]
    assert count(idle, sprite.IRIS) > 0 and count(blink, sprite.IRIS) == 0          # the blink closes her eyes
    assert count(talk, sprite.IRIS) == 0 and eye_white(talk) == 0                   # happy closed eyes
    assert eye_white(alarm) > eye_white(idle) + 20                                  # huge white eyes
    assert mouth(alarm) > mouth(FRAMES[("talk", sprite.TALK_STEPS - 1)])            # the biggest mouth of all
    assert count(talk, sprite.BLUSH) > count(idle, sprite.BLUSH)


def test_picking_a_frame():
    assert sprite.frame_key("idle", 0.9, blink=True) == ("idle", True)
    assert sprite.frame_key("talk", 0.0) == ("talk", 0)
    assert sprite.frame_key("talk", 1.0) == ("talk", sprite.TALK_STEPS - 1)
    assert sprite.frame_key("alarm", 0.5) == ("alarm", 1)
    assert sprite.frame_key("talk", 7.0) == ("talk", sprite.TALK_STEPS - 1)          # out of range is safe
    assert sprite.frame_key("alarm", -1.0) == ("alarm", 0)
    assert all(sprite.frame_key(m, l, b) in FRAMES for m in ("idle", "talk", "alarm")
               for l in (0.0, 0.33, 0.5, 0.99) for b in (False, True))


def test_each_mood_face_is_its_own_picture():
    pictures = [FRAMES[(face, i)].tobytes() for face in sprite.FACES for i in range(sprite.FACE_STEPS)]
    others = [FRAMES[key].tobytes() for key in sprite._base_order()]
    assert len(set(pictures)) == len(pictures)                                      # every face and step differs
    assert not set(pictures) & set(others)                                          # none repeats an old frame


def test_a_face_mouth_opens_with_loudness():
    """Each face changes only around her mouth from step to step, and moves through all its steps."""
    for face in sprite.FACES:
        assert sprite.frame_key(face, 0.0, frames=FRAMES) == (face, 0)
        assert sprite.frame_key(face, 0.5, frames=FRAMES) == (face, 1)
        assert sprite.frame_key(face, 1.0) == (face, sprite.FACE_STEPS - 1)
        closed = FRAMES[(face, 0)]
        for i in range(1, sprite.FACE_STEPS):
            changed = [(x, y) for y in range(sprite.CELLS) for x in range(sprite.CELLS)
                       if closed.getpixel((x, y)) != FRAMES[(face, i)].getpixel((x, y))]
            assert changed, (face, i)
            assert all(26 <= x <= 37 and 34 <= y <= 41 for x, y in changed), (face, i)   # only the mouth area


def test_the_old_eleven_frames_are_unchanged():
    from PIL import Image
    sheet = Image.open(sprite.SHEET_PATH).convert("RGBA")
    assert sheet.size == (sprite.CELLS * len(sprite._frame_order()), sprite.CELLS)
    for i, key in enumerate(sprite._base_order()):
        assert sheet.crop((i * sprite.CELLS, 0, (i + 1) * sprite.CELLS, sprite.CELLS)).tobytes() \
            == FRAMES[key].tobytes(), key


def test_a_missing_face_falls_back_to_talking():
    old = {key: image for key, image in FRAMES.items() if key[0] not in sprite.FACES}   # an 11-frame sheet
    for face in sprite.FACES:
        assert sprite.frame_key(face, 1.0, frames=old) == ("talk", sprite.TALK_STEPS - 1)
        assert sprite.frame_key(face, 0.0, frames=old) == ("talk", 0)
    assert sprite.frame_key("something-new", 0.5, frames=old) == ("idle", False)     # unknown mood: never crashes


def test_an_old_eleven_frame_sheet_still_loads():
    from PIL import Image
    folder = tempfile.mkdtemp()
    old_sheet = os.path.join(folder, "old_sheet.png")
    Image.open(sprite.SHEET_PATH).crop((0, 0, sprite.CELLS * 11, sprite.CELLS)).save(old_sheet)
    real = sprite.SHEET_PATH
    sprite.SHEET_PATH = old_sheet
    try:
        frames = sprite.build_frames()
    finally:
        sprite.SHEET_PATH = real
    assert set(frames) == set(sprite._base_order())
    assert frames[("idle", False)].tobytes() == FRAMES[("idle", False)].tobytes()   # his art, not the code drawing


def test_glow_is_green_for_talking_and_red_for_danger():
    frame = FRAMES[("talk", 2)]
    assert count(frame, sprite.GLOW) == 0 and count(frame, sprite.GLOW_ALARM) == 0
    talk = sprite.with_glow(frame, "talk", 0.5)
    alarm = sprite.with_glow(FRAMES[("alarm", 1)], "alarm", 0.5)
    assert count(talk, sprite.GLOW) > 50 and count(talk, sprite.GLOW_ALARM) == 0
    assert count(alarm, sprite.GLOW_ALARM) > count(talk, sprite.GLOW)                # the danger ring is thicker


def test_each_face_glows_in_its_own_colour():
    body = FRAMES[("idle", False)]
    assert len(set(sprite.GLOW_COLOURS.values())) == len(sprite.GLOW_COLOURS)       # no two moods share a colour
    for face in sprite.FACES:
        glowing = sprite.with_glow(FRAMES[(face, 1)], face, 0.5, outline_of=body)
        assert count(glowing, sprite.GLOW_COLOURS[face]) > 50, face
        assert count(glowing, sprite.GLOW) == 0, face


def test_the_glow_rings_her_body_not_the_marks_around_her():
    """The excited face has sparkles in the empty space left of her head: with her idle frame as the
    outline, none of them gets a ring of its own."""
    body, excited = FRAMES[("idle", False)], FRAMES[("excited", 1)]
    colour = sprite.GLOW_COLOURS["excited"]
    left = (0, 0, 10, 40)                                                          # sparkles, no Maria
    assert count(excited.crop(left), (255, 224, 70)) > 0                            # the sparkles are there
    assert count(sprite.with_glow(excited, "excited", 0.5).crop(left), colour) > 0  # old way: they glowed
    assert count(sprite.with_glow(excited, "excited", 0.5, outline_of=body).crop(left), colour) == 0


def test_window_picture_is_enlarged_in_whole_blocks():
    frame = FRAMES[("idle", False)]
    still = compose(frame, block=3)
    assert still.size == (sprite.CELLS * 3, sprite.CELLS * 3)
    assert count(still, sprite.GLOW) == 0
    assert still.getpixel((96, 90)) == still.getpixel((98, 92)) == frame.getpixel((32, 30))     # one block = 3x3 pixels
    speaking = compose(FRAMES[("talk", 4)], block=3, mood="talk", level=0.8, speaking=True)
    assert speaking.size == still.size and count(speaking, sprite.GLOW) > 0
    shaken = compose(FRAMES[("alarm", 2)], block=3, mood="alarm", level=1.0, speaking=True, shake=3)
    assert shaken.size == still.size and count(shaken, sprite.GLOW_ALARM) > 0


def test_frame_bytes_are_bgra_with_colour_scaled_by_alpha():
    from PIL import Image
    data = _to_premultiplied_bgra(Image.new("RGBA", (1, 1), (200, 100, 50, 128)))
    blue, green, red, alpha = data
    assert alpha == 128 and (abs(red - 100), abs(green - 50), abs(blue - 25)) <= (1, 1, 1)


# ---------------------------------------------------------------- the mood goes with each spoken line

def test_speech_queue_carries_the_mood():
    import core.tts as tts
    spoken = []
    real_speak, real_muted = tts.speak, tts.get_setting
    tts.get_setting = lambda key: False if key == "TTS_MUTED" else real_muted(key)
    tts.speak = lambda text, mood="talk", captured_at=None: spoken.append((text, mood))
    try:
        tts.speak_in_thread("Creeper behind you!", mood="alarm")
        tts.speak_in_thread("Nice, gold over there.")
        tts._speech_queue.put("an old-style plain string")        # still accepted
        tts._speech_queue.join()
    finally:
        tts.speak, tts.get_setting = real_speak, real_muted
    assert spoken == [("Creeper behind you!", "alarm"), ("Nice, gold over there.", "talk"),
                      ("an old-style plain string", "talk")]


# ---------------------------------------------------------------- windows that leave the game's focus alone

def test_windows_show_and_hide_without_taking_focus():
    import tkinter as tk
    from ui import win_focus
    root = tk.Tk()
    try:
        win_focus.start_hidden(root)
        assert not win_focus.is_shown(root)
        assert win_focus.toggle(root) is True and win_focus.is_shown(root)
        if win_focus.AVAILABLE:
            style = win_focus._user32.GetWindowLongW(win_focus.handle(root), -20)
            assert style & 0x08000000                                      # WS_EX_NOACTIVATE
            assert win_focus._user32.GetForegroundWindow() != win_focus.handle(root)
        assert win_focus.toggle(root) is False and not win_focus.is_shown(root)
        entry = tk.Entry(root)
        win_focus.typing_field(entry)                                      # must not raise
    finally:
        root.destroy()


# ---------------------------------------------------------------- moving and resizing her

def test_she_starts_in_her_corner_and_goes_where_she_was_put():
    from ui.speaking_overlay import placement
    screen, desktop = (1920, 1080), (0, 0, 1920, 1080)
    assert placement(-1, -1, 128, 1.0, screen, desktop) == (1920 - 128 - 24, 1080 - 128 - 24, 2, 128)
    assert placement(100, 200, 128, 1.0, screen, desktop) == (100, 200, 2, 128)
    # at 150% Windows scaling the saved spot and size grow with the screen (3 pixels per block)
    assert placement(100, 200, 128, 1.5, (2880, 1620), (0, 0, 2880, 1620)) == (150, 300, 3, 192)
    # a spot on a screen that is gone (or far off) puts her back in her corner
    assert placement(5000, 5000, 128, 1.0, screen, desktop)[:2] == (1920 - 128 - 24, 1080 - 128 - 24)
    # a second screen to the left of the main one has negative positions, and that is fine
    assert placement(-1000, 100, 128, 1.0, screen, (-1920, 0, 3840, 1080))[:2] == (-1000, 100)


def test_scrolling_makes_her_bigger_or_smaller_around_her_middle():
    from ui.speaking_overlay import placement, resized
    assert resized(100, 100, 128, 1, 1.0) == (68, 68, 192)                       # one block bigger, same middle
    assert resized(100, 100, 192, -1, 1.0) == (132, 132, 128)
    assert resized(100, 100, 64, -1, 1.0)[2] == 64                               # never smaller than 64
    assert resized(0, 0, 640, 1, 1.0)[2] == 640                                  # never bigger than 640
    # at 150% the saved numbers come back as the same place and size
    x, y, size = resized(150, 300, 192, 1, 1.5)
    assert placement(x, y, size, 1.5, (2880, 1620), (0, 0, 2880, 1620))[2:] == (4, 256)


def test_move_mode_draws_a_frame_you_can_grab():
    from PIL import Image
    from ui.speaking_overlay import with_move_frame
    framed = with_move_frame(Image.new("RGBA", (128, 128), (0, 0, 0, 0)))
    assert framed.getpixel((64, 64))[3] > 0                                      # empty space can be clicked too
    assert framed.getpixel((0, 0))[3] == 255 and framed.getpixel((127, 64))[3] == 255     # the dashed border
    border = {framed.getpixel((i, 0))[:3] for i in range(128)}
    assert border == {(255, 255, 255), (0, 0, 0)}                               # white and black dashes


def test_the_place_settings_exist_with_safe_limits():
    import config
    from core import settings
    assert (config.ADMIN_DEFAULTS["OVERLAY_X"], config.ADMIN_DEFAULTS["OVERLAY_Y"]) == (-1, -1)
    assert config.ADMIN_DEFAULTS["OVERLAY_SIZE"] == 128
    assert settings._coerce("OVERLAY_SIZE", 5000) == 640 and settings._coerce("OVERLAY_SIZE", 1) == 64
    assert settings._coerce("OVERLAY_X", -300) == -300                          # a screen on the left


def test_move_mode_takes_the_mouse_and_gives_it_back():
    import time
    import tkinter as tk
    if sys.platform != "win32":
        return
    from ui import speaking_overlay as so
    saved = {}
    real_setting, real_save = so._setting, so._save_settings
    so._setting = lambda key, default: saved.get(key, default)                 # never touch the real settings file
    so._save_settings = lambda **values: saved.update(values)
    root = tk.Tk()
    root.withdraw()
    overlay = so.SpeakingOverlay(root, hide_from_capture=False)
    seen = []
    so.on_move_mode_change(seen.append)
    try:
        assert overlay.active and not so.move_mode_on()
        style = lambda: overlay._user32.GetWindowLongW(overlay.hwnd, so._GWL_EXSTYLE)
        assert style() & so._WS_EX_TRANSPARENT                                  # click-through while playing
        assert so.toggle_move_mode() is True and so.move_mode_on()
        assert not style() & so._WS_EX_TRANSPARENT                              # now the mouse reaches her
        assert so.toggle_move_mode() is False
        assert style() & so._WS_EX_TRANSPARENT                                  # and goes through again
        assert seen == [True, False]

        saved.update(OVERLAY_X=100, OVERLAY_Y=100, OVERLAY_SIZE=128)
        overlay._place()
        scale = overlay._scale
        assert overlay._placed[:2] == (round(100 * scale), round(100 * scale))   # goes where she was put
        before = overlay._placed[2]
        overlay.set_move_mode(True)

        class Wheel:
            delta = 120
        overlay._on_wheel(Wheel())                                               # scroll up: one block bigger
        assert overlay._placed[2] == before + sprite.CELLS
        assert saved["OVERLAY_SIZE"] > 128

        # right-click (or the button) in the middle of a drag keeps where she was dragged to
        overlay._drag = overlay._cursor() + (500, 400)          # pressed while she stood at (500, 400)
        overlay.set_move_mode(False)
        assert overlay._drag is None and not overlay.moving
        assert (saved["OVERLAY_X"], saved["OVERLAY_Y"]) == (round(500 / scale), round(400 / scale))

        # Windows switching pixel sizes in the middle of a drag drops the drag instead of saving a wrong spot
        overlay.set_move_mode(True)
        saved.clear()
        overlay._drag = overlay._cursor() + (500, 400)
        overlay._scale += 0.5                                    # as if the scale was different when she was grabbed
        overlay._place()
        assert overlay._drag is None and saved == {}

        # "Reset position" in the middle of a drag: letting go afterwards does not undo the reset
        from core import settings
        real_reset, settings.reset = settings.reset, lambda key: None   # never touch the real settings file
        try:
            overlay._drag = overlay._cursor() + (500, 400)
            so.reset_place()
            assert overlay._drag is None
            overlay._on_release(None)
            assert saved == {}
        finally:
            settings.reset = real_reset
        overlay.set_move_mode(False)
        root.update()
    finally:
        so._setting, so._save_settings = real_setting, real_save
        so._move_listeners.remove(seen.append)
        overlay.active = False
        so._instance = None
        root.destroy()


def test_one_failed_frame_does_not_stop_the_overlay_for_good():
    import time
    import tkinter as tk
    if sys.platform != "win32":
        return
    from ui import speaking_overlay as so
    root = tk.Tk()
    root.withdraw()
    overlay = so.SpeakingOverlay(root, hide_from_capture=False)
    try:
        assert overlay.active
        def pump(seconds):
            end = time.time() + seconds
            while time.time() < end:
                root.update()
                time.sleep(0.03)
        pump(2.5)                                                    # the sprite frames are built in a helper thread
        assert overlay._frames is not None
        real_push = overlay._push
        calls = []

        def broken(image, opacity):
            calls.append(1)
            raise OSError("Windows said no")

        overlay._push = broken
        overlay._last_frame = None                                   # force a redraw
        pump(1.5)
        assert calls and overlay._failures >= 1
        assert overlay.active                                        # it keeps trying instead of stopping for good
        overlay._push = real_push
        overlay._last_frame = None
        before = overlay._failures
        pump(1.0)
        assert overlay._failures == before and overlay.active        # and works again once Windows does
    finally:
        overlay.active = False
        root.destroy()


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
