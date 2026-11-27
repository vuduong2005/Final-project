r"""Checks that one line can carry several moods: each sentence gets its own mood, Lauriel speaks each one its
own way, and the on-screen face changes while the line plays.

Run from the realtime_ai_assistant folder:
    venv\Scripts\python.exe tests\test_mood_sentences.py
"""
import os
import sys
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("ROBOFLOW_API_KEY", "test-key-not-real")   # config refuses to load without one

import numpy as np

from core import lauriel_voice as lv
from core import speech_state, tts
from core.emotion import moods_for_parts

SR = 22050
FIELDS = {"length_scale", "noise_scale", "noise_w_scale", "speaker_id"}
MIXED = "Oh no, you lost all your diamonds. We can find more. Wow, look at that cave!"

LINES = [
    MIXED,
    "Oh my gosh, seriously?! That's amazing!",
    "Seriously?! You are going for armor?",
    "Oh no. You lost it all. There is a cow over there.",
    "Wait, what? Where did that come from?",
    "Creeper behind you, run!",
    "Watch out behind you. Run!",
    "Bring e.g. a pickaxe. Mr. Steve has one.",
    "Hi! Ok. Yes. Go.",
    "No full stop at the end",
    "Hmm... , what is that !",
    "",
]


def test_each_sentence_gets_its_own_mood():
    assert moods_for_parts(["Oh no, you lost it.", "Let's go back.", "Wow, a cave!"]) == ["sad", "talk", "excited"]
    assert moods_for_parts([]) == []


def test_seriously_with_praise_after_it_is_happy_in_both_sentences():
    assert moods_for_parts(["Oh my gosh, seriously?!", "That's amazing!"]) == ["excited", "excited"]
    assert moods_for_parts(["Seriously?!", "You fell in again."]) == ["annoyed", "talk"]
    assert moods_for_parts(["Ugh, seriously?!", "That's amazing!"]) == ["annoyed", "excited"]   # "ugh" stays annoyed
    assert moods_for_parts(["Stop that.", "Wow, awesome, amazing!"]) == ["annoyed", "excited"]


def _moods(line):
    return moods_for_parts([original for _, original in lv.sentence_groups(line)])


def test_seriously_about_a_find_or_a_gift_is_excited():
    for line in ("Lapis! Seriously?!", "Oh my gosh, GOLD! Seriously?!", "Seriously?! Double iron and gold?",
                 "Wait, is that coal? Seriously?!", "Seriously?! You made me a cake?", "Seriously?! A cake for me?",
                 "Oh my gosh, seriously?! A DIAMOND!"):
        assert _moods(line)[0] == "excited", (line, _moods(line))


def test_her_real_replies_to_a_cake_are_excited():
    for line in ("Seriously?! A chocolate cake – you’re the best!",
                 "Seriously?! A chocolate cake? You are the best friend ever!",
                 "Seriously?! Chocolate cake?! You're the best, I'm already drooling!",
                 "Seriously?! Chocolate cake? You shouldn't have – but I'm so glad you did!",
                 "Seriously?! A chocolate cake – that's amazing! You shouldn't have, but… thank you so much!"):
        assert _moods(line)[0] == "excited", (line, _moods(line))


def test_seriously_about_a_complaint_stays_annoyed():
    for line in ("Seriously?! You are going for armor? Let's find more iron first.",   # the iron is two sentences away
                 "Ugh, seriously?! There is iron right there.", "Seriously? Don't touch my diamonds!",
                 "Seriously?! Not the lava again.", "Seriously?! That's a crime against cake!",
                 "Seriously?! Wait for me!", "Seriously?! You're testing my patience!",
                 "Stop that, seriously?! My gold!", "Seriously?!"):
        assert _moods(line)[0] == "annoyed", (line, _moods(line))


def test_the_groups_follow_the_voice_code_s_joining_and_keep_every_original_word():
    for line in LINES:
        groups = lv.sentence_groups(line)
        originals = lv.split_sentences(line)
        assert [spoken for spoken, _ in groups] == lv.join_short_sentences(originals), line
        assert " ".join(original for _, original in groups) == " ".join(originals), (line, groups)


def test_a_joined_sentence_keeps_the_mood_of_its_original_words():
    pieces = lv.split_mood_pieces("Seriously?! You are going for armor?", moods_for_parts)
    assert {mood for _, _, mood in pieces} == {"annoyed"}               # "Seriously, you are ..." alone would be "talk"


def test_one_mood_for_the_whole_line_cuts_it_exactly_as_before():
    for line in LINES:
        for mood in ("talk", "sad", "excited", "annoyed"):
            mine = lv.split_mood_pieces(line, lambda parts: [mood] * len(parts))
            assert [(piece, pause) for piece, pause, _ in mine] == lv.split_pieces(line, lv.recipe_for(mood)), (line, mood)


def test_between_two_moods_the_longer_pause_wins():
    pieces = lv.split_mood_pieces("We can build it again. Stop that right now.", moods_for_parts)
    assert [mood for _, _, mood in pieces] == ["talk", "annoyed"]
    assert pieces[0][1] == max(lv.recipe_for("talk").dot, lv.recipe_for("annoyed").dot) == 0.55
    assert pieces[-1][1] == 0.0
    back = lv.split_mood_pieces("Stop that right now. We can build it again.", moods_for_parts)
    assert back[0][1] == 0.55


def test_a_short_piece_keeps_the_face_next_to_it():
    face = speech_state.face_timeline
    assert face([(0.0, 1.0, "sad"), (1.4, 0.3, "talk"), (2.0, 1.0, "excited")]) == [(0.0, "sad"), (2.0, "excited")]
    assert face([(0.0, 0.3, "talk"), (0.5, 1.0, "sad")]) == [(0.0, "sad")]           # a short first piece: the next face
    assert face([(0.0, 1.0, "sad"), (1.2, 0.3, "talk")]) == [(0.0, "sad")]
    assert face([(0.0, 0.4, "sad"), (0.5, 0.4, "sad"), (1.0, 1.0, "talk")]) == [(0.0, "sad"), (1.0, "talk")]  # counted together
    assert face([(0.0, 0.2, "talk"), (0.3, 0.5, "sad")]) == [(0.0, "sad")]           # all short: the longest
    assert face([]) == []


def test_the_face_changes_while_the_line_plays():
    speech_state.begin([0.5] * 90, now=100.0, mood="sad", timeline=[(0.0, "sad"), (1.0, "talk"), (2.0, "excited")])
    try:
        assert [speech_state.mood(now=100.0 + t) for t in (0.0, 0.99, 1.0, 1.9, 2.5, 9.0)] == \
               ["sad", "sad", "talk", "talk", "excited", "excited"]
        assert speech_state.level(now=100.5) == 0.5                        # the mouth still follows the loudness
    finally:
        speech_state.end()
    assert speech_state.mood() is None
    speech_state.begin([0.5], now=100.0, mood="alarm")                     # without a timeline: as before
    try:
        assert speech_state.mood(now=105.0) == "alarm"
    finally:
        speech_state.end()


class FakeVoice:
    """Half a second of tone for every piece; records the speaker each piece was asked for."""
    class config:
        sample_rate = SR
        speaker_id_map = {"normal": 0, "happy_75": 6, "angry_75": 8, "sad": 4}

    def __init__(self):
        self.calls = []

    def synthesize(self, text, syn_config=None):
        self.calls.append((text, syn_config))
        chunk = mock.Mock()
        chunk.audio_float_array = (0.3 * np.sin(2 * np.pi * 200 * np.arange(SR // 2) / SR)).astype(np.float32)
        return [chunk]


def _lauriel(text, mood, starts=None):
    voice = FakeVoice()
    path = os.path.join(os.environ.get("TEMP", "."), "mood_sentences_check.wav")
    try:
        with mock.patch.object(tts, "_get_piper_voice", lambda model_path=None: voice), \
                mock.patch.object(tts, "_synthesis_fields", FIELDS), \
                mock.patch.object(lv, "TAIL_WORDS", ""), mock.patch.object(lv, "RELEASE_MS", 0):
            assert tts._generate_piper_wav(text, path, tts.voice_style(mood), tts.LAURIEL_MODEL_PATH, "normal",
                                           mood=mood, starts=starts)
        with wave.open(path, "rb") as wav:
            return voice, wav.getnframes() / wav.getframerate()
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_lauriel_speaks_each_sentence_with_its_own_speaker_and_says_where_it_starts():
    starts = []
    voice, seconds = _lauriel("I am so sorry about that. We can build it again. Wow, look at that cave!", "auto", starts)
    speakers = [config.speaker_id for _, config in voice.calls]
    moods = [mood for _, _, mood in starts]
    assert len(starts) == len(voice.calls)
    assert moods[0] == "sad" and "talk" in moods and moods[-1] == "excited"
    assert speakers == [{"sad": 4, "talk": 0, "excited": 6}[mood] for mood in moods]
    assert voice.calls[0][1].noise_scale == 0.85                           # sadness has its own noise numbers
    pieces = lv.split_mood_pieces("I am so sorry about that. We can build it again. Wow, look at that cave!", moods_for_parts)
    expected, at = [], 0.0
    for _, pause, _ in pieces:
        expected.append(at)
        at += 0.5 + pause
    assert all(abs(start - want) < 0.01 for (start, _, _), want in zip(starts, expected)), (starts, expected)
    assert all(abs(spoken - 0.5) < 0.01 for _, spoken, _ in starts)
    assert abs(seconds - (at + tts.LAURIEL_END_SILENCE)) < 0.05


def test_a_danger_warning_stays_one_mood():
    starts = []
    voice, _ = _lauriel("Oh no, a creeper! Wow, run away now!", "alarm", starts)
    assert {mood for _, _, mood in starts} == {"alarm"}


def _spoken_with(mood, rate, fill):
    """Run speak() with a made-up four-second line; returns what speech_state was told."""
    seen = {}

    def fake_generate(text, path, style=None, starts=None, **voice):
        seen["asked_for_starts"] = starts is not None
        if starts is not None:
            starts.extend(fill)
        with wave.open(path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SR)
            wav.writeframes(b"\x10\x27" * SR * 4)
        return True

    def fake_play(path, line_mood, since):
        seen["state"] = speech_state._current
        return True

    style = {**tts.voice_style("talk"), "rate": rate}
    with mock.patch.object(tts, "_generate_piper_wav", fake_generate), mock.patch.object(tts, "_play", fake_play), \
            mock.patch.object(tts, "voice_style", lambda mood="talk": style), \
            mock.patch.object(tts, "get_setting", lambda key: {"TTS_MUTED": False, "TTS_VOLUME": 1.0}[key]), \
            mock.patch.object(tts, "_voice_kwargs", lambda mood: {"mood": mood}), \
            mock.patch.object(tts, "_tts_engine_ready", True):
        tts.speak(MIXED, mood)
    return seen


def test_the_speed_up_moves_the_face_changes_earlier():
    seen = _spoken_with("auto", 1.25, [(0.0, 1.0, "sad"), (1.25, 1.0, "excited")])
    assert seen["state"][4] == [(0.0, "sad"), (1.0, "excited")], seen["state"][4]


def test_other_voices_get_estimated_times_by_word_count():
    seen = _spoken_with("auto", 1.0, [])                                  # Amy and Maria report no starts
    timeline = seen["state"][4]
    assert [face for _, face in timeline] == ["sad", "talk", "excited"], timeline
    words = [len(s.split()) for s in lv.split_sentences(MIXED)]
    assert abs(timeline[1][0] - 4.0 * words[0] / sum(words)) < 0.05, timeline
    assert 0 < timeline[1][0] < timeline[2][0] < 4.0


def test_a_line_with_one_given_mood_is_left_alone():
    seen = _spoken_with("sad", 1.0, [])
    assert not seen["asked_for_starts"] and seen["state"][3] == "sad" and seen["state"][4] == []


def test_the_app_asks_for_a_mood_per_sentence():
    source = (Path(__file__).resolve().parent.parent / "main.py").read_text(encoding="utf-8")
    assert source.count('mood="auto"') == 2 and 'mood="alarm" if danger else "auto"' in source
    assert tts.voice_style("auto") == tts.voice_style("talk")
    assert tts.voice_target("auto") == tts.voice_target("talk")
    for since in (0.0, float("inf")):                                      # it gives way to a warning like any chatter
        assert tts._cut_requested("auto", since) == tts._cut_requested("talk", since)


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
