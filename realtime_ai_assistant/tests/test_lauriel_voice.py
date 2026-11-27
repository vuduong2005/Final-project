r"""Checks Lauriel's voice recipe (core/lauriel_voice.py) and how core/tts.py uses it: which speaker and pauses a mood gets,
how a line is cut up, the gate that keeps soft word ends, and one real run with the installed model (skipped when
lauriel.onnx is not next to the app). Plays no sound and writes no settings file.

Run from the realtime_ai_assistant folder:
    venv\Scripts\python.exe tests\test_lauriel_voice.py
"""
import os
import sys
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("ROBOFLOW_API_KEY", "test-key-not-real")

import numpy as np

from core import lauriel_voice as lv
from core import settings
from core.emotion import moods_for_parts
import core.tts as tts

settings._schedule_save = lambda: None
for _key in ("TTS_SPEED", "TTS_VOICE", "LAURIEL_VARIATION", "LAURIEL_RHYTHM", "LAURIEL_SOFTNESS"):
    settings.reset(_key)

SR = 22050
FIELDS = {"speaker_id", "length_scale", "noise_scale", "noise_w_scale"}      # what this Piper's SynthesisConfig accepts (set by the real voice loader)


def test_every_face_has_a_recipe_and_unknown_moods_speak_like_talk():
    for mood in ("talk", "alarm", "excited", "blushing", "annoyed", "sad", "stunned"):
        assert mood in lv.RECIPES
    assert lv.recipe_for("something new") is lv.RECIPES["talk"]
    assert lv.recipe_for("alarm").speaker == "scared_60" and lv.recipe_for("annoyed").speaker == "angry_75"
    assert lv.recipe_for("excited").speaker == "happy_75" and lv.recipe_for("stunned").speaker == "surprised_40"   # surprise = 40% surprised, 60% calm
    assert lv.recipe_for("sad").speaker == "sad"


def test_a_missing_blended_speaker_falls_back_to_its_base_speaker():
    ids = {"normal": 0, "happy": 1, "scared": 2}
    assert lv.speaker_name_in(ids, lv.recipe_for("alarm")) == "scared"             # an old six-speaker file has no scared_60
    assert lv.speaker_name_in({**ids, "scared_60": 6}, lv.recipe_for("alarm")) == "scared_60"


def test_talk_and_warnings_are_cut_at_sentences_only():
    pieces = lv.split_pieces("Oh no, there is a creeper right behind you, run! My health is almost gone.", lv.recipe_for("alarm"))
    assert pieces == [("Oh no, there is a creeper right behind you, run,!", 0.40), ("My health is almost gone.", 0.0)]
    talk = lv.split_pieces("It is late, we should build. Come on.", lv.recipe_for("talk"))
    assert [p for p, _ in talk] == ["It is late, we should build.", "Come on."] and talk[0][1] == 0.40


def test_clause_moods_cut_at_commas_with_a_shorter_pause():
    pieces = lv.split_pieces("Yes, we did it, we finally built the whole house! Thank you so much for helping me, you are the best!", lv.recipe_for("excited"))
    assert [p for p, _ in pieces] == ["Yes, we did it,", "we finally built the whole house,!", "Thank you so much for helping me,", "you are the best,!"]
    assert [round(a, 2) for _, a in pieces] == [0.15, 0.40, 0.15, 0.0]
    angry = lv.split_pieces("I told you, do not touch that! Why do you never listen?", lv.recipe_for("annoyed"))
    assert [round(a, 2) for _, a in angry] == [0.25, 0.55, 0.0]


def test_a_very_short_clause_is_joined_to_the_next_one():
    pieces = lv.split_pieces("Wait, what? Where did all these zombies come from, did you see that?", lv.recipe_for("stunned"))
    assert pieces[0][0] == "Wait, what, where did all these zombies come from,"      # "Wait, what?" (2 words) is joined to the next sentence: said alone it is far too strong
    pieces = lv.split_pieces("Oh no, there is a creeper right behind you, run!", lv.recipe_for("sad"))
    assert pieces == [("Oh no, there is a creeper right behind you, run,!", 0.0)]    # "Oh no," and "run!" are joined to their neighbour
    assert lv.split_pieces("Wow, did you see that explosion?", lv.recipe_for("excited"))[0][0] == "Wow, did you see that explosion,?"


def test_a_one_word_sentence_is_joined_to_the_next_and_a_question_ends_softly():
    r = lv.recipe_for("annoyed")
    assert lv.split_pieces("Seriously?! You are going for armor?", r) == [("Seriously, you are going for armor,?", 0.0)]   # no stretched S, no hard cut
    assert lv.split_pieces("Wow! I did it.", lv.recipe_for("talk")) == [("Wow, I did it.", 0.0)]                        # "I" keeps its capital
    assert lv.split_pieces("Seriously?!", r) == [("Seriously?!", 0.0)]                                                  # alone: nothing to join to
    assert lv.split_pieces("Wow! Yes! We did it.", lv.recipe_for("talk")) == [("Wow, yes, we did it.", 0.0)]       # chains of short sentences join
    alarm = lv.split_pieces("Look out, a creeper is right behind you! Run!", lv.recipe_for("alarm"))
    assert alarm == [("Look out, a creeper is right behind you, run,!", 0.0)]         # a last one-word sentence joins the one before
    assert lv.split_pieces("It is late. I am tired. I.", lv.recipe_for("talk"))[-1][0].endswith("I am tired, I.")   # "I" keeps its capital
    assert lv.question_end_fix("Don't you think that sounds amazing?") == "Don't you think that sounds amazing,?"
    assert lv.question_end_fix("Really?") == "Really?" and lv.question_end_fix("Is it ok,?") == "Is it ok,?"            # short or already fixed: unchanged
    assert lv.question_end_fix("It is great!") == "It is great,!"                      # "!" gets the comma too (a lapis was cut off)
    assert lv.question_end_fix("It is great.") == "It is great."                        # a full stop is left alone
    lv.TEXT_FIXES = False
    try:
        assert lv.split_pieces("Seriously?! You are going for armor?", r)[0][0] == "Seriously?!"                      # the switch turns both off
    finally:
        lv.TEXT_FIXES = True


def test_a_spoken_tail_is_added_to_exclamations_and_cut_off_again():
    assert lv.with_spoken_tail("it is amazing,!") == "it is amazing, you know!"
    assert lv.with_spoken_tail("That’s amazing!") == "That’s amazing, you know!"    # two words get it too (heard cut off in a game)
    assert lv.with_spoken_tail("Run!") == "Run!"                                # a single word: unchanged
    assert lv.with_spoken_tail("It is great.") == "It is great." and lv.with_spoken_tail("Is it great?") == "Is it great?"
    tone = lambda seconds: 0.5 * np.sin(2 * np.pi * 200 * np.arange(int(SR * seconds)) / SR)
    word, pause, tail = tone(0.5), np.zeros(int(SR * 0.12)), tone(0.45)
    cut = lv.cut_spoken_tail(np.concatenate([word, pause, tail]), SR)
    assert cut is not None and 0.5 * SR < len(cut) < 0.62 * SR                  # cut in the pause, a little after the first word
    assert lv.cut_spoken_tail(tone(1.0), SR) is None                            # no pause: nothing to cut (the caller speaks the piece plain)
    assert lv.cut_spoken_tail(np.concatenate([word, pause, tone(0.1)]), SR) is None   # the "tail" is too short to be the extra words
    assert lv.cut_spoken_tail(np.zeros(100), SR) is None


def test_the_tail_is_only_used_when_it_can_be_cut_off():
    voice = FakeVoice()                                                          # its sound has no pause, so the cut fails
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_tail_check.wav")
    try:
        with mock.patch.object(tts, "_get_piper_voice", lambda model_path=None: voice), mock.patch.object(tts, "_synthesis_fields", FIELDS):
            assert tts._generate_piper_wav("Look at that, it is amazing!", path, tts.voice_style("excited"), tts.LAURIEL_MODEL_PATH, "happy_75", mood="excited")
        spoken = [c[0] for c in voice.calls]
        assert spoken[-2:] == ["it is amazing, you know!", "it is amazing,!"]    # first with the tail; it could not be cut, so then the plain piece
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_joining_sentences_keeps_acronyms_and_lowers_only_ordinary_words():
    talk = lv.recipe_for("talk")
    assert lv.split_pieces("Careful! HP is low.", talk) == [("Careful, HP is low.", 0.0)]
    assert lv.split_pieces("Watch out. TNT!", talk) == [("Watch out, TNT,!", 0.0)]
    assert lv.split_pieces("Wait. A creeper is here.", talk) == [("Wait, a creeper is here.", 0.0)]
    assert lv.split_pieces("Wait. I'm here now.", talk) == [("Wait, I'm here now.", 0.0)]


def test_a_short_form_does_not_end_a_sentence():
    assert lv.split_sentences("Use a tool, e.g. a pickaxe.") == ["Use a tool, e.g. a pickaxe."]
    assert lv.split_sentences("Mr. Steve is here. Say hello.") == ["Mr. Steve is here.", "Say hello."]
    assert lv.split_sentences("It costs 1.5 coins. I.e. not much.") == ["It costs 1.5 coins.", "I.e. not much."]
    assert lv.split_sentences("It took 5 ms. Nice work there!") == ["It took 5 ms.", "Nice work there!"]    # milliseconds, not "Ms."
    assert lv.split_sentences("Ms. Alex is here.") == ["Ms. Alex is here."]
    assert lv.split_sentences("") == [] and lv.split_sentences("... !") == []


def test_a_question_that_also_shouts_gets_no_tail():
    assert lv.with_spoken_tail("Are you serious,?!") == "Are you serious,?!"        # the tail would remove its question sound
    assert lv.with_spoken_tail("What did you do!?") == "What did you do!?"
    assert lv.with_spoken_tail("Look at that,!") == "Look at that, you know!"


def test_the_tail_cut_never_goes_back_into_real_words():
    tone = lambda seconds: 0.5 * np.sin(2 * np.pi * 200 * np.arange(int(SR * seconds)) / SR)
    gap = lambda seconds: np.zeros(int(SR * seconds))
    # word, pause, word, pause, a tail that is too short: cutting at the earlier pause would remove the second word
    assert lv.cut_spoken_tail(np.concatenate([tone(0.5), gap(0.12), tone(0.3), gap(0.12), tone(0.15)]), SR) is None
    # a tiny dip inside the tail words is walked past, to the real pause before them
    cut = lv.cut_spoken_tail(np.concatenate([tone(0.5), gap(0.12), tone(0.2), gap(0.03), tone(0.15)]), SR)
    assert cut is not None and len(cut) < 0.62 * SR
    # at half speed (slowness 2) the tail lasts twice as long and is still found
    slow = np.concatenate([tone(1.0), gap(0.2), tone(1.4)])
    assert lv.cut_spoken_tail(slow, SR) is None and lv.cut_spoken_tail(slow, SR, slowness=2.0) is not None


def test_the_release_fades_the_end_of_a_piece_out():
    tone = 8000 * np.sin(2 * np.pi * 200 * np.arange(SR // 2) / SR)               # stops at full level, like a cut-off word
    out = lv.add_release(tone, SR, 150)
    assert len(out) > len(tone) and np.allclose(out[: SR // 4], tone[: SR // 4])  # longer, and the word itself is untouched
    assert np.abs(out[-int(SR * 0.02):]).max() < 0.2 * np.abs(tone).max()          # it dies away
    assert lv.add_release(tone, SR, 0) is tone and len(lv.add_release(np.ones(100), SR, 150)) == 100


def test_the_mood_reaches_lauriel_and_not_the_other_voices():
    with mock.patch.object(tts, "voice_target", lambda mood="talk": (tts.LAURIEL_MODEL_PATH, "normal")):
        assert tts._voice_kwargs("sad")["mood"] == "sad"
    with mock.patch.object(tts, "voice_target", lambda mood="talk": (tts.PIPER_MODEL_PATH, None)):
        assert tts._voice_kwargs("sad") == {}


def test_odd_text_gives_no_crash():
    r = lv.recipe_for("sad")
    assert lv.split_pieces("", r) == [] and lv.split_pieces("...", r) == [] and lv.split_pieces(None, r) == []
    assert lv.split_pieces("Hello there", r) == [("Hello there", 0.0)]              # no full stop at the end: still said


def test_the_gate_keeps_the_soft_end_of_a_word_but_quiets_a_real_pause():
    t = np.arange(SR * 2) / SR
    loud = np.where(t < 0.5, 8000 * np.sin(2 * np.pi * 200 * t), 0.0)
    tail = np.where((t >= 0.5) & (t < 0.62), 40 * np.sin(2 * np.pi * 200 * t), 0.0)     # a soft end, far below the gate's level
    rng = np.random.default_rng(3)
    x = loud + tail + rng.normal(0, 5, len(t))
    y = lv.gate_hold(x, SR)
    soft = slice(int(SR * 0.52), int(SR * 0.60))
    pause = slice(int(SR * 1.2), int(SR * 1.8))
    assert np.std(y[soft]) > 0.8 * np.std(x[soft])                                   # the soft end is kept (the hold)
    assert np.std(y[pause]) < 0.2 * np.std(x[pause])                                 # the pause is turned down
    assert len(lv.gate_hold(np.ones(10), SR)) == 10                                  # too short to measure: unchanged


def test_the_end_of_a_piece_is_cut_only_where_it_is_silent():
    t = np.arange(SR) / SR
    x = np.where(t < 0.5, 1000 * np.sin(2 * np.pi * 200 * t), 0.0)
    y = lv.trim_silent_end(x, SR)
    assert int(SR * 0.5) < len(y) <= int(SR * (0.5 + lv.KEEP_AFTER_LAST_SOUND)) + 2   # kept a little after the last sound
    assert len(lv.trim_silent_end(np.zeros(100), SR)) == 100                          # nothing loud: left alone
    assert len(lv.trim_silent_end(np.zeros(0), SR)) == 0


class FakeVoice:
    """Records what Lauriel's path asks Piper for: the speaker and noise per piece."""
    class config:
        sample_rate = SR
        speaker_id_map = {"normal": 0, "happy": 1, "scared": 2, "angry": 3, "sad": 4, "surprised": 5,
                          "happy_75": 6, "happy_50": 7, "angry_75": 8, "scared_60": 9}

    def __init__(self):
        self.calls = []

    def synthesize(self, text, syn_config=None):
        self.calls.append((text, syn_config))
        chunk = mock.Mock()
        chunk.audio_float_array = (0.3 * np.sin(2 * np.pi * 200 * np.arange(SR // 2) / SR)).astype(np.float32)
        return [chunk]


class PausingVoice(FakeVoice):
    """Like FakeVoice, but words spoken with the tail have a pause before the tail, as the real model does."""
    def synthesize(self, text, syn_config=None):
        chunk = super().synthesize(text, syn_config)[0]
        if text.endswith(lv.TAIL_WORDS):
            chunk.audio_float_array = np.concatenate([chunk.audio_float_array, np.zeros(SR // 8, np.float32), chunk.audio_float_array[: int(SR * 0.45)]])
        return [chunk]


def test_a_cut_tail_is_not_in_the_finished_line():
    voice = PausingVoice()
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_cut_tail_check.wav")
    try:
        with mock.patch.object(tts, "_get_piper_voice", lambda model_path=None: voice), mock.patch.object(tts, "_synthesis_fields", FIELDS), \
                mock.patch.object(lv, "RELEASE_MS", 0):
            assert tts._generate_piper_wav("That is really great!", path, tts.voice_style("talk"), tts.LAURIEL_MODEL_PATH, "normal", mood="talk")
        assert [c[0] for c in voice.calls] == ["That is really great, you know!"]      # one synthesis: the cut worked
        with wave.open(path, "rb") as w:
            assert w.getnframes() / w.getframerate() < 0.5 + 0.1 + tts.LAURIEL_END_SILENCE   # the 0.45 s tail is gone
    finally:
        if os.path.exists(path):
            os.remove(path)


def _run(mood, text):
    voice = FakeVoice()
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_recipe_check.wav")
    try:
        with mock.patch.object(tts, "_get_piper_voice", lambda model_path=None: voice), mock.patch.object(tts, "_synthesis_fields", FIELDS), \
                mock.patch.object(lv, "TAIL_WORDS", ""), mock.patch.object(lv, "RELEASE_MS", 0):          # (the tail and the release have their own tests)
            assert tts._generate_piper_wav(text, path, tts.voice_style(mood), tts.LAURIEL_MODEL_PATH, "normal", mood=mood)
        with wave.open(path, "rb") as w:
            return voice, w.getnframes() / w.getframerate()
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_each_mood_uses_its_speaker_noise_and_pauses():
    voice, seconds = _run("alarm", "Creeper behind you! Run away!")
    assert [c[1].speaker_id for c in voice.calls] == [9, 9] and len(voice.calls) == 2
    assert abs(seconds - (0.5 + 0.40 + 0.5 + tts.LAURIEL_ALARM_END_SILENCE)) < 0.05                 # one pause between, a short end silence
    voice, seconds = _run("talk", "It is late. Build now.")
    assert [c[1].speaker_id for c in voice.calls] == [0, 0]
    assert voice.calls[0][1].noise_scale == settings.get("LAURIEL_VARIATION")                       # the normal speaker follows her sliders
    assert abs(seconds - (0.5 + 0.40 + 0.5 + tts.LAURIEL_END_SILENCE)) < 0.05
    voice, _ = _run("sad", "I am so sorry, I could not save it.")
    assert voice.calls[0][1].speaker_id == 4 and (voice.calls[0][1].noise_scale, voice.calls[0][1].noise_w_scale) == (0.85, 1.1)
    voice, _ = _run("excited", "Yes, we did it, we built it all!")
    assert [c[1].speaker_id for c in voice.calls] == [6, 6] and voice.calls[0][1].noise_scale == tts.LAURIEL_NOISE[0]
    voice, _ = _run("stunned", "Whoa, did you see that?")
    assert voice.calls[0][1].speaker_id == 0                                                         # (this fake model has no surprised_40: the calm base speaker)
    voice, _ = _run("never heard of it", "Hello there my friend.")
    assert voice.calls[0][1].speaker_id == 0


def test_an_old_model_without_blended_speakers_still_speaks():
    voice = FakeVoice()
    voice.config = type("C", (), {"sample_rate": SR, "speaker_id_map": {"normal": 0, "happy": 1, "scared": 2}})
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_old_model_check.wav")
    try:
        with mock.patch.object(tts, "_get_piper_voice", lambda model_path=None: voice), mock.patch.object(tts, "_synthesis_fields", FIELDS):
            assert tts._generate_piper_wav("Look out behind you!", path, tts.voice_style("alarm"), tts.LAURIEL_MODEL_PATH, "scared", mood="alarm")
        assert voice.calls[0][1].speaker_id == 2                                                     # scared_60 is missing: the plain scared speaker
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_nothing_to_say_makes_no_file():
    voice = FakeVoice()
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_nothing_check.wav")
    with mock.patch.object(tts, "_get_piper_voice", lambda model_path=None: voice):
        assert tts._generate_piper_wav("...", path, tts.voice_style("talk"), tts.LAURIEL_MODEL_PATH, "normal", mood="talk") is False
    assert not os.path.exists(path) and voice.calls == []


def test_the_real_model_speaks_every_mood():
    if not tts.lauriel_available():
        print("     (skipped: lauriel.onnx is not installed)")
        return
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_real_check.wav")
    try:
        for mood in lv.RECIPES:
            assert tts._generate_piper_wav("Look at that, it is a diamond, we did it!", path, tts.voice_style(mood), tts.LAURIEL_MODEL_PATH,
                                           lv.recipe_for(mood).speaker, mood=mood), mood
            with wave.open(path, "rb") as w:
                audio = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
                assert w.getnframes() / w.getframerate() > 1.0 and np.abs(audio).max() > 1000, mood
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_the_real_model_tail_can_be_cut_at_slow_and_normal_speed():
    if not tts.lauriel_available():
        print("     (skipped: lauriel.onnx is not installed)")
        return
    voice = tts._get_piper_voice(tts.LAURIEL_MODEL_PATH)
    piece = "Heads up, skeleton in front of you,!"
    try:
        for speed in (0.5, 1.1, 1.8):
            settings.update("TTS_SPEED", speed)
            config = tts._build_synthesis_config({**tts.voice_style("alarm"), "noise": 0.667, "noise_w": 0.8}, voice.config.speaker_id_map["scared_60"])
            say = lambda words: np.concatenate([c.audio_float_array for c in voice.synthesize(words, syn_config=config)]).astype(np.float64)
            cuts = 0
            for _ in range(6):
                cut = lv.cut_spoken_tail(say(lv.with_spoken_tail(piece)), voice.config.sample_rate, config.length_scale)
                if cut is not None:
                    cuts += 1
                    plain = len(say(piece))
                    assert 0.75 * plain < len(cut) < 1.35 * plain, (speed, len(cut) / plain)   # no lost words, no tail left over
            assert cuts >= 4, (speed, cuts)
    finally:
        settings.reset("TTS_SPEED")


class AwVoice(FakeVoice):
    """"Aw, ..." comes out as a sound, a 0.1 s pause and more sound; the first sound follows the take's speed.
    `no_pause` = how many of the first normal-speed takes come out without the pause (-1: every take)."""
    def __init__(self, no_pause=0):
        super().__init__()
        self.no_pause = no_pause

    def synthesize(self, text, syn_config=None):
        self.calls.append((text, syn_config))
        tone = lambda seconds: (0.3 * np.sin(2 * np.pi * 200 * np.arange(int(SR * seconds)) / SR)).astype(np.float32)
        stretch = syn_config.length_scale * settings.get("TTS_SPEED") * tts.voice_style("talk")["speed"]     # 1.0 = normal
        broken = self.no_pause < 0 or (stretch < 1.1 and self.no_pause > 0)
        if broken and self.no_pause > 0:
            self.no_pause -= 1
        pause = np.zeros(0 if broken else SR // 10, np.float32)
        chunk = mock.Mock()
        chunk.audio_float_array = np.concatenate([tone(0.3 * stretch), pause, tone(0.5)])
        return [chunk]


def _speak_aw(text, mood="blushing", voice=None):
    voice = voice or AwVoice()
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_aw_check.wav")
    try:
        with mock.patch.object(tts, "_get_piper_voice", lambda model_path=None: voice), mock.patch.object(tts, "_synthesis_fields", FIELDS), \
                mock.patch.object(lv, "TAIL_WORDS", ""), mock.patch.object(lv, "RELEASE_MS", 0):
            assert tts._generate_piper_wav(text, path, tts.voice_style(mood), tts.LAURIEL_MODEL_PATH, "normal", mood=mood)
        with wave.open(path, "rb") as w:
            return voice, w.getnframes() / w.getframerate()
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_aww_is_respelled_for_the_voice_only():
    assert lv.respell_aw("Aww, thanks. Awww! So awww, ok.") == "Aw, thanks. Aw! So aw, ok."
    assert lv.respell_aw("Awwesome law, paws") == "Awwesome law, paws"
    pieces = lv.split_mood_pieces("Aww, thank you, that is so sweet!", moods_for_parts)
    assert pieces[0][2] == "blushing" and pieces[0][0].startswith("Aww,")        # the written line keeps "Aww"
    voice, _ = _speak_aw("Awww that is a very small pig.", "talk")
    assert [c[0] for c in voice.calls] == ["Aw that is a very small pig."]       # no comma: respelled, one take
    assert lv.starts_with_aw("Aw, thank you,") and not lv.starts_with_aw("Aw,") and not lv.starts_with_aw("So, aw, ok")


def test_the_pause_after_aw_must_be_where_aw_can_end():
    tone = np.sin(2 * np.pi * 200 * np.arange(SR) / SR) * 10000
    gap = np.zeros(SR // 10)
    found = lv.aw_pause(np.concatenate([tone[: int(SR * 0.3)], gap, tone[: SR // 2]]), SR)
    assert found and abs(found[0] / SR - 0.3) < 0.02 and abs(found[1] / SR - 0.4) < 0.02
    assert lv.aw_pause(np.concatenate([tone[: SR // 20], gap, tone]), SR) is None              # too early
    assert lv.aw_pause(np.concatenate([tone, tone[: SR // 2], gap, tone]), SR) is None         # too late
    assert lv.aw_pause(np.concatenate([tone[: SR // 2], gap]), SR) is None                     # nothing after it
    assert lv.aw_pause(np.zeros(SR), SR) is None and lv.aw_pause(np.zeros(0), SR) is None


def test_a_slow_aw_is_joined_to_the_rest_at_normal_speed():
    voice, seconds = _speak_aw("Aww, thank you very much.", "talk")
    assert [c[0] for c in voice.calls] == ["Aw, thank you very much."] * 2
    assert abs(voice.calls[0][1].length_scale / voice.calls[1][1].length_scale - lv.AW_SLOWER) < 0.001
    want = 0.3 * lv.AW_SLOWER + lv.AW_PAUSE_KEEP * 2 + 0.5                       # slow "Aw", the kept pause, the normal rest
    assert abs(seconds - tts.LAURIEL_END_SILENCE - want) < 0.05, seconds


def test_only_the_take_without_a_pause_is_tried_again():
    voice, seconds = _speak_aw("Aww, thank you very much.", "talk", AwVoice(no_pause=1))
    assert len(voice.calls) == 3
    assert abs(seconds - tts.LAURIEL_END_SILENCE - (0.3 * lv.AW_SLOWER + lv.AW_PAUSE_KEEP * 2 + 0.5)) < 0.05, seconds


def test_without_a_clear_pause_the_normal_take_is_used():
    voice, seconds = _speak_aw("Aww, thank you very much.", "talk", AwVoice(no_pause=-1))
    assert len(voice.calls) == lv.AW_TRIES * 2
    assert abs(seconds - tts.LAURIEL_END_SILENCE - 0.8) < 0.05, seconds           # 0.3 s + 0.5 s, nothing slowed


def test_a_warning_is_not_held_up_for_a_longer_aw():
    voice, _ = _speak_aw("Aww, a creeper is behind you!", "alarm")
    assert len(voice.calls) == 1 and voice.calls[0][0].startswith("Aw, a creeper"), voice.calls


def test_an_exclamation_keeps_the_spoken_tail_in_the_normal_take():
    voice = AwVoice()
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_aw_tail_check.wav")
    try:
        with mock.patch.object(tts, "_get_piper_voice", lambda model_path=None: voice), mock.patch.object(tts, "_synthesis_fields", FIELDS):
            assert tts._generate_piper_wav("Aww, you built that for me!", path, tts.voice_style("talk"), tts.LAURIEL_MODEL_PATH, "normal", mood="talk")
        said = [c[0] for c in voice.calls]
        assert not said[0].endswith(lv.TAIL_WORDS) and said[1].endswith(lv.TAIL_WORDS), said    # slow take plain, normal take with tail
        assert all(text.startswith("Aw, ") for text in said), said
    finally:
        if os.path.exists(path):
            os.remove(path)


def main():
    tests =[(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
            passed += 1
        except Exception as e:
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\nALL OK ({passed} of {len(tests)} tests passed)" if passed == len(tests) else f"\nSOME CHECKS FAILED ({passed} of {len(tests)} tests passed)")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
