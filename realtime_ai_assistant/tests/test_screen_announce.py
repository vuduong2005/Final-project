r"""Checks core/screen_announce.py: a line from the screen text goes to the voice, the chat window and
the session report. The voice is faked.

Run from the realtime_ai_assistant folder:
    venv\Scripts\python.exe tests\test_screen_announce.py
"""
import os
import queue
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("ROBOFLOW_API_KEY", "test-key-not-real")

from core.screen_announce import make_announcer


def setup():
    spoken, messages = [], queue.Queue()
    report = os.path.join(tempfile.mkdtemp(), "report.txt")
    announce = make_announcer(messages, report, speak=lambda text, **kw: spoken.append((text, kw)))
    return announce, spoken, messages, report


def result(kind, text):
    return {"response": text, "kind": kind, "noticed_at": 100.0, "ready_at": 101.25}


def test_a_heard_warning_is_urgent_and_logged_with_its_wait():
    announce, spoken, messages, report = setup()
    announce(result("heard", "I hear a zombie on your left!"))
    assert spoken == [("I hear a zombie on your left!", {"mood": "alarm", "urgent": True, "captured_at": 100.0})]
    assert messages.get_nowait() == ("AI", "I hear a zombie on your left!")
    text = open(report, encoding="utf-8").read()
    assert "SCREEN EVENT (heard)" in text and "zombie on your left" in text and "Ready after: 1.25s" in text


def test_a_death_line_is_not_urgent():
    announce, spoken, messages, report = setup()
    announce(result("death", "Oh no, you've got this!"))
    announce(result("advancement", "Nice, Stone Age!"))
    assert [kw["urgent"] for _, kw in spoken] == [False, False]
    assert all(kw["mood"] in ("auto", "talk") for _, kw in spoken), spoken
    assert open(report, encoding="utf-8").read().count("SCREEN EVENT") == 2


def test_other_lines_let_the_voice_pick_the_mood_per_sentence():
    announce, spoken, _, _ = setup()
    with mock.patch.dict(sys.modules, {"core.emotion": types.SimpleNamespace(moods_for_parts=None)}):
        announce(result("death", "Oh no. You've got this!"))
        announce(result("advancement", "Nice, Stone Age!"))
        announce(result("heard", "I hear a zombie!"))
    assert [kw["mood"] for _, kw in spoken] == ["auto", "auto", "alarm"]


def test_without_the_mood_voice_code_they_are_spoken_normally():
    announce, spoken, _, _ = setup()
    with mock.patch.dict(sys.modules, {"core.emotion": None}):               # importing it fails
        announce(result("death", "Oh no. You've got this!"))
    assert spoken[0][1]["mood"] == "talk"


def test_a_report_that_cannot_be_written_does_not_stop_the_voice():
    spoken = []
    announce = make_announcer(queue.Queue(), os.path.join(tempfile.mkdtemp(), "no", "such", "report.txt"),
                              speak=lambda text, **kw: spoken.append(text))
    announce(result("heard", "I hear a spider!"))
    assert spoken == ["I hear a spider!"]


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
