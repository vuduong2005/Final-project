r"""Checks core/emotion.py: which face Maria shows for a line, from its words.

Run from the realtime_ai_assistant folder:
    venv\Scripts\python.exe tests\test_emotion.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.emotion import mood_for
from ui import maria_sprite

EXAMPLES = [
    ("Oh no, you lost all your diamonds...", "sad"),
    ("I'm sorry, that was a rough fall.", "sad"),
    ("You died again. Too bad, the house was nearly done.", "sad"),
    ("Wait, what? Where did that come from?", "stunned"),
    ("No way, did you just jump over that ravine?", "stunned"),
    ("Wow, look at all those diamonds!", "excited"),
    ("Awesome, you did it!", "excited"),
    ("Seriously? Not the lava again.", "annoyed"),
    ("Ugh, come on, stop that.", "annoyed"),
    ("Ugh, seriously?! You're testing my patience!", "annoyed"),          # a real line from the logs
    ("Aww, thank you, that's so sweet!", "blushing"),
    ("Aww, thanks!", "blushing"),
    ("You’re the best, I’m flattered.", "blushing"),       # curly apostrophes from the model
]

STAY_NORMAL = [
    "There's a cow over there.",
    "Let me know when you want to go mining.",
    "What are you building today?",            # a normal question is not "what?!"
    "Those flowers would look nice by the door.",
    "Somewhere around here there should be a village.",   # "no way" hides in no word here
    "Mr. Wowbagger says hi.",                   # "wow" inside another word does not count
    # real lines from the game logs that must not change her face:
    "Nice, emerald over there! Seriously, that's fantastic!",     # "seriously" as a happy word
    "Aww, cute little pig there!",                                 # "aww" about an animal is not shy
    "Hey there! So you want to go exploring huh?",                 # a friendly "huh"
    "Because you're always spotting things I miss, like that emerald!",
    "Let's go mine some diamonds!",
    # everyday game talk the code review found showing a wrong face:
    "Come on, let's go mining!",
    "Want to go again?",
    "Like I told you, iron is below.",
    "How did the build go?",
    "There's no way through here",
    "So what? Let's keep going.",
    "Did you just find diamonds?",
    "Are you lost?",
    "You lost some health, eat something.",
    "Oh no worries, take your time.",
    "Oh no problem at all.",
    "Rude! A zombie just hit you.",
    "Thanks for asking!",
    "Have you lost your way?",
    "Oh no, no problem at all!",
    "",
]


def test_each_face_is_found():
    for text, face in EXAMPLES:
        assert mood_for(text) == face, (text, mood_for(text))


def test_ordinary_lines_keep_the_talking_face():
    for text in STAY_NORMAL:
        assert mood_for(text) == "talk", (text, mood_for(text))
    assert mood_for(None) == "talk"


def test_ties_go_to_the_more_serious_face():
    assert mood_for("Oh no... thanks for trying though.") == "sad"     # sad beats blushing
    assert mood_for("Wow, seriously?") == "annoyed"                    # annoyed beats excited


def test_every_answer_has_a_picture():
    faces = set(maria_sprite.FACES) | {"talk"}
    for text, _ in EXAMPLES:
        assert mood_for(text) in faces
    assert set(face for _, face in EXAMPLES) == set(maria_sprite.FACES)   # every face can be reached


def test_a_face_mood_keeps_her_normal_voice():
    import os
    os.environ.setdefault("ROBOFLOW_API_KEY", "test-key-not-real")   # config refuses to load without one
    from core import tts
    for face in maria_sprite.FACES:
        assert tts.voice_style(face) == tts.voice_style("talk")             # only danger changes her voice
        assert tts.voice_target(face) == tts.voice_target("talk")
        for since in (0.0, float("inf")):                                   # and it yields like ordinary chatter
            assert tts._cut_requested(face, since) == tts._cut_requested("talk", since)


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
