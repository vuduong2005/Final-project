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
    ("Sorry, I could not save your dog.", "sad"),                 # a bare "sorry" at the start of a sentence
    ("The village is quiet now, and the sky is grey. Sorry, I miss it.", "sad"),   # "sorry" in a later sentence
    ("I am sorry.", "sad"),
    ("Sorry!", "sad"),
    ("We are really sorry to hear that.", "sad"),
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
    ("Aww, you built that for me!", "blushing"),          # something done for her
    ("Awww, you made me a little house!", "blushing"),
    ("Aw, you remembered!", "blushing"),
    ("You’re the best, I’m flattered.", "blushing"),       # curly apostrophes from the model
]

STAY_NORMAL = [
    "Aww, wait for me!",                                    # "aww" is shy only for something done for her
    "Aww, you left me behind.",
    "Aww, look at that little pig by the water.",
    "You built that for me?",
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
    "Don't be sorry, it happens.",
    "No need to be sorry, you did great.",
    "Sorry what, I did not catch that?",           # a mishearing, not sadness
    "Sorry to bother, but there is a cow.",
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


def test_a_sorry_that_is_not_sadness_keeps_her_normal_face():
    for text in ("Don't be so sorry, it happens.", "Do not feel sorry, you are fine.", "You don't have to be sorry.", "No need to say sorry.",
                 "Sorry, I did not catch that.", "Sorry, I can't help with that.", "Sorry, can you say that again?", "Sorry, pardon?"):
        assert mood_for(text) == "talk", (text, mood_for(text))
    assert mood_for("Sorry, what was that?") != "sad"
    assert mood_for("Wait. Sorry, I did not catch that.") == "talk"
    for text in ("I'm so sorry, what a shame.", "I am so sorry, what happened to your dog?", "Sorry, I could not save your dog.",
                 "I'm so sorry, I couldn't get there in time.", "I'm so sorry. I can't help you bring it back.",
                 "So sorry, I did not get to your dog in time.", "I am sorry, I could not understand how much that house meant to you.",
                 "I'm sorry, I couldn't hear the creeper coming.", "I cannot be sorry enough, I am so sorry."):
        assert mood_for(text) == "sad", (text, mood_for(text))


def test_a_seriously_followed_by_praise_is_excited():
    for text in ("Oh my gosh, seriously?! That’s amazing!",              # a real line from the logs: she used the angry voice
                 "Seriously?! That is so cool!", "For real? Awesome!", "Seriously? This is incredible."):
        assert mood_for(text) == "excited", (text, mood_for(text))
    for text in ("Seriously?! Amazing, you fell in the lava again.", "Seriously?! You broke my beautiful house!",
                 "Ugh, seriously?! That's amazing.", "Wow, seriously?"):
        assert mood_for(text) == "annoyed", (text, mood_for(text))


def test_a_face_mood_keeps_the_voice_choice_and_priority():
    # Which voice and how urgent: the same for every face. (Lauriel then picks a speaker per mood: test_lauriel_voice.)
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
