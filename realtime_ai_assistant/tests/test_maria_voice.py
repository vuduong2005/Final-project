r"""Checks that Maria's own trained voice (maria.onnx, two speakers: calm and scared) is used correctly:
which model and speaker a line gets, the fallback to the standard voice when the model is missing, the
setting, and the Status window's switch. The last test uses the real model when it is installed.
Plays no sound and writes no settings file.

Run from the realtime_ai_assistant folder:
    venv\Scripts\python.exe tests\test_maria_voice.py
"""
import os
import sys
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("ROBOFLOW_API_KEY", "test-key-not-real")

from core import settings
import core.tts as tts

# Start from the defaults, in memory only (the player's own saved choices must not change these tests)
settings._schedule_save = lambda: None
for _key in ("TTS_MODEL", "TTS_VOICE", "TTS_SPEED", "TTS_VOLUME", "MARIA_VARIATION", "MARIA_RHYTHM", "MARIA_SOFTNESS",
             "LAURIEL_VARIATION", "LAURIEL_RHYTHM", "LAURIEL_SOFTNESS"):
    settings.reset(_key)


class Model:
    """Pick the voice model for a test without touching config_overrides.json."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.before = settings.get("TTS_MODEL")
        settings.update("TTS_MODEL", self.name)

    def __exit__(self, *exc):
        settings.update("TTS_MODEL", self.before)


def installed(yes=True, lauriel=False):
    """Pretend Maria's model file is (or is not) installed. Lauriel's file is pretended missing unless asked for, so
    a real lauriel.onnx lying next to the app cannot change what these tests see."""
    return mock.patch.multiple(tts, maria_available=lambda: yes, lauriel_available=lambda: lauriel)


# ---------------------------------------------------------------- the setting

def test_the_voice_model_setting_accepts_only_amy_or_maria():
    assert settings.get("TTS_MODEL") == "amy"                                  # the default: nothing changes until chosen
    with Model("maria"):
        assert settings.get("TTS_MODEL") == "maria"
    for bad in ("bob", "", None, 1):
        try:
            settings.update("TTS_MODEL", bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should not be accepted")
    assert settings.get("TTS_MODEL") == "amy"


# ---------------------------------------------------------------- which voice and speaker a line gets

def test_amy_is_used_unless_maria_is_chosen_and_installed():
    with installed(True):
        assert tts.voice_target("talk") == (tts.PIPER_MODEL_PATH, None)         # setting is amy
        assert tts.voice_target("alarm") == (tts.PIPER_MODEL_PATH, None)
    with Model("maria"), installed(False):
        assert tts.voice_target("talk") == (tts.PIPER_MODEL_PATH, None)         # chosen, but the file is missing: Amy
        assert tts.voice_target("alarm") == (tts.PIPER_MODEL_PATH, None)


def test_maria_speaks_calm_for_normal_lines_and_scared_for_warnings():
    with Model("maria"), installed(True):
        assert tts.voice_target("talk") == (tts.MARIA_MODEL_PATH, "normal")
        assert tts.voice_target("alarm") == (tts.MARIA_MODEL_PATH, "scared")


def test_lauriel_is_chosen_only_when_set_and_installed():
    with Model("lauriel"):
        assert settings.get("TTS_MODEL") == "lauriel"
        with installed(False, lauriel=True):
            assert tts.voice_target("talk") == (tts.LAURIEL_MODEL_PATH, "normal")       # Maria's file is not needed
            assert tts.voice_target("alarm") == (tts.LAURIEL_MODEL_PATH, "scared")
        with installed(True, lauriel=False):
            assert tts.voice_target("talk") == (tts.PIPER_MODEL_PATH, None)             # file missing: Amy, never Maria
    with Model("maria"), installed(True, lauriel=True):
        assert tts.voice_target("talk") == (tts.MARIA_MODEL_PATH, "normal")             # choosing Maria still gives Maria


def test_lauriel_has_its_own_path_and_maria_only_softens_her_normal_speaker():
    soft, lauriel = [], []

    class FakeVoice:
        class config:
            speaker_id_map = {"normal": 0, "scared": 2}

        def synthesize_wav(self, text, wav_file, syn_config=None):
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(b"\x00\x10" * 2000)

    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_soft_check.wav")
    try:
        with mock.patch.object(tts, "_get_piper_voice", lambda model_path=None: FakeVoice()),                 mock.patch.object(tts, "soften_highs", lambda p, a: soft.append(a)),                 mock.patch.object(tts, "_generate_lauriel_wav", lambda t, p, st, mood: lauriel.append(mood) or True):
            for model, speaker, want_soft, want_lauriel in ((tts.LAURIEL_MODEL_PATH, "normal", 0, 1), (tts.LAURIEL_MODEL_PATH, "scared", 0, 1),
                                                            (tts.MARIA_MODEL_PATH, "normal", 1, 0), (tts.MARIA_MODEL_PATH, "scared", 0, 0)):
                soft.clear(); lauriel.clear()
                assert tts._generate_piper_wav("Hello there.", path, tts.voice_style("talk"), model, speaker, mood="sad")
                assert (len(soft), len(lauriel)) == (want_soft, want_lauriel), (model, speaker, soft, lauriel)
            lauriel.clear(); tts._generate_piper_wav("Hi.", path, tts.voice_style("talk"), tts.LAURIEL_MODEL_PATH, "normal", mood="excited")
            assert lauriel == ["excited"]                                          # the mood reaches Lauriel's recipe
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_polish_lauriel_quiets_the_pauses_keeps_the_speech_and_adds_silence_at_the_end():
    import numpy as np
    sr = 22050
    t = np.arange(sr) / sr
    rng = np.random.default_rng(1)
    hiss = rng.normal(0, 20, sr)                                              # quiet noise everywhere
    speech = np.where((t > 0.3) & (t < 0.7), 8000 * np.sin(2 * np.pi * 200 * t), 0.0)   # loud tone in the middle
    x = np.clip(hiss + speech, -32768, 32767).astype("<i2")
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_polish_check.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(x.tobytes())
    try:
        assert tts.polish_lauriel(path, 0.5)
        with wave.open(path, "rb") as w:
            out = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
        assert len(out) == sr + int(sr * tts.LAURIEL_END_SILENCE)             # silence was added, nothing was cut
        assert np.abs(out[-int(sr * 0.25):]).max() == 0                       # the added end is silent
        assert out[int(sr * 0.05):int(sr * 0.15)].std() < 0.3 * x[int(sr * 0.05):int(sr * 0.15)].astype(float).std()   # pause hiss turned down
        assert out[int(sr * 0.4):int(sr * 0.6)].std() > 0.8 * x[int(sr * 0.4):int(sr * 0.6)].astype(float).std()     # speech kept
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_polish_lauriel_leaves_a_broken_file_alone():
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_polish_missing.wav")
    assert not os.path.exists(path)
    assert tts.polish_lauriel(path, 0.5) is False                             # logged, no crash


def test_each_voice_model_has_its_own_noise_settings():
    assert tts.lauriel_noise("normal") == (0.35, 0.75)                         # her defaults, not Maria's 0.85 / 1.0
    assert tts.lauriel_noise("scared") == tts.LAURIEL_NOISE and tts.lauriel_noise("happy") == tts.LAURIEL_NOISE
    assert tts.voice_noise(tts.MARIA_MODEL_PATH, "normal") == (0.85, 1.0)
    try:
        settings.update("LAURIEL_VARIATION", 0.5)
        settings.update("LAURIEL_RHYTHM", 0.9)
        assert tts.voice_noise(tts.LAURIEL_MODEL_PATH, "normal") == (0.5, 0.9)
        assert tts.voice_noise(tts.MARIA_MODEL_PATH, "normal") == (0.85, 1.0)  # Maria's sliders are untouched
        settings.update("MARIA_VARIATION", 1.0)
        assert tts.voice_noise(tts.LAURIEL_MODEL_PATH, "normal") == (0.5, 0.9)  # and hers are not moved by Maria's
    finally:
        for key in ("LAURIEL_VARIATION", "LAURIEL_RHYTHM", "MARIA_VARIATION"):
            settings.reset(key)


def test_the_warning_cache_key_changes_with_lauriels_softness():
    style = tts.voice_style("alarm")
    try:
        with Model("lauriel"), installed(False, lauriel=True):
            before = tts._warning_key("Watch out!", style)
            settings.update("LAURIEL_SOFTNESS", 0.9)
            assert tts._warning_key("Watch out!", style) != before
            settings.reset("LAURIEL_SOFTNESS")
            assert tts._warning_key("Watch out!", style) == before
            settings.update("MARIA_SOFTNESS", 0.9)                              # Maria's slider is not hers
            assert tts._warning_key("Watch out!", style) == before
    finally:
        settings.reset("LAURIEL_SOFTNESS")
        settings.reset("MARIA_SOFTNESS")


def test_a_very_short_clip_still_gets_softness_and_the_end_silence():
    import numpy as np
    from core import lauriel_voice
    sr = 22050
    path = os.path.join(os.environ.get("TEMP", "."), "lauriel_short_check.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((np.ones(300) * 1000).astype("<i2").tobytes())
    try:
        assert tts.polish_lauriel(path, 0.5)                                    # 300 samples: shorter than the gate's window
        with wave.open(path, "rb") as w:
            assert w.getnframes() == 300 + int(sr * tts.LAURIEL_END_SILENCE)
    finally:
        if os.path.exists(path):
            os.remove(path)
    assert len(lauriel_voice.gate_hold(np.ones(10), sr)) == 10                  # too short to gate: returned as it is


def test_status_window_shows_each_voices_own_sliders():
    from ui.status_window import StatusWindow
    with installed(True, lauriel=True):
        window = StatusWindow({})
        try:
            with mock.patch.object(tts, "speak_test"):
                window.model_var.set("lauriel")
                window._on_model_change()
                assert window.lauriel_sliders.winfo_manager() and not window.maria_sliders.winfo_manager()
                window._on_live_slider("LAURIEL_SOFTNESS", 0.2)
                assert settings.get("LAURIEL_SOFTNESS") == 0.2 and settings.get("MARIA_SOFTNESS") == 0.0
                window.model_var.set("maria")
                window._on_model_change()
                assert window.maria_sliders.winfo_manager() and not window.lauriel_sliders.winfo_manager()
            window._on_reset_voice()
            assert settings.get("LAURIEL_SOFTNESS") == 0.3 and window.live_sliders["LAURIEL_SOFTNESS"][0].get() == 0.3
            assert settings.get("LAURIEL_VARIATION") == 0.35 and settings.get("LAURIEL_RHYTHM") == 0.75
        finally:
            for key in ("LAURIEL_SOFTNESS", "LAURIEL_VARIATION", "LAURIEL_RHYTHM", "TTS_MODEL"):
                settings.reset(key)
            window.window.destroy()


def test_the_softness_filter_turns_down_only_the_high_sounds():
    import numpy as np
    rate = 22050
    t = np.arange(rate) / rate
    tone = lambda hz: 0.3 * np.sin(2 * np.pi * hz * t)
    path = os.path.join(os.environ.get("TEMP", "."), "softness_check.wav")

    def write(x):
        with wave.open(path, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes((x * 32767).astype("<i2").tobytes())

    def level(hz):
        write(tone(hz))
        before = tts.soften_highs(path, 0.0)
        assert before is False                                                  # 0 = off: file untouched
        tts.soften_highs(path, 1.0)
        with wave.open(path, "rb") as w:
            data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
            assert w.getnframes() == rate                                       # same length
        return np.abs(data).max() / 32767

    try:
        low, high = level(500), level(8000)
        assert low > 0.28                                                       # a low voice sound is kept
        assert high < 0.3 * 0.3                                                 # an 8 kHz hiss is turned down a lot (14 dB is x0.2)
        assert settings.get("MARIA_SOFTNESS") == 0.0                            # off by default
        settings.update("MARIA_SOFTNESS", 5)
        assert settings.get("MARIA_SOFTNESS") == 1.0                            # clamped
    finally:
        settings.reset("MARIA_SOFTNESS")
        if os.path.exists(path):
            os.remove(path)


def test_the_warning_cache_key_changes_with_her_noise_numbers():
    style = tts.voice_style("alarm")
    with Model("maria"), installed(True):
        before = tts._warning_key("Watch out!", style)
        with mock.patch.object(tts, "MARIA_NOISE", {"scared": (0.5, 0.5)}):     # as if the scared noise were adjustable
            assert tts._warning_key("Watch out!", style) != before
        assert tts._warning_key("Watch out!", style) == before
    tts._warning_key("Watch out!", style)                                      # Amy (no speaker) must not crash


def test_the_synthesis_config_carries_the_speaker():
    tts._get_piper_voice()                                                     # learns this Piper version's field names
    assert tts._build_synthesis_config(None, 1).speaker_id == 1
    assert tts._build_synthesis_config(None, None).speaker_id in (None, 0)


# ---------------------------------------------------------------- speak() end to end (fake voices, no sound)

def spoken_with(mood):
    """Run speak() and report which model file and speaker_id it asked Piper for."""
    seen = {}

    class FakeVoice:
        class config:
            speaker_id_map = {"normal": 0, "scared": 4}

        def synthesize_wav(self, text, wav_file, syn_config=None):
            seen["speaker"] = syn_config.speaker_id
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(b"\x00\x10" * 2000)

    def fake_load(path, *a, **k):
        seen["model"] = path
        return FakeVoice()

    with mock.patch.object(tts, "_piper_voices", {}), mock.patch.object(tts.PiperVoice, "load", fake_load), \
            mock.patch.object(tts.winsound, "PlaySound", lambda *a: None):
        tts.speak("Watch out!", mood)
    return seen


def test_speak_uses_the_chosen_model_and_speaker():
    with Model("maria"), installed(True):
        talk, alarm = spoken_with("talk"), spoken_with("alarm")
    assert talk["model"] == alarm["model"] == tts.MARIA_MODEL_PATH
    assert talk["speaker"] == 0 and alarm["speaker"] == 4      # normal = 0, scared = 4 in the six-speaker model
    with installed(True):
        amy = spoken_with("alarm")
    assert amy["model"] == tts.PIPER_MODEL_PATH and amy["speaker"] in (None, 0)


# ---------------------------------------------------------------- the Status window's switch

def test_status_window_shows_the_voice_switch_only_when_maria_is_installed():
    from ui.status_window import StatusWindow, MODEL_CHOICES
    assert [value for value, _ in MODEL_CHOICES] == ["amy", "maria", "lauriel"]
    with installed(True):
        window = StatusWindow({})
        try:
            with mock.patch.object(tts, "speak_test") as sample:
                window.model_var.set("maria")
                window._on_model_change()
                assert settings.get("TTS_MODEL") == "maria" and sample.called   # applied, and she says a sample
                window._on_reset_voice()
                assert settings.get("TTS_MODEL") == "amy" and window.model_var.get() == "amy"
        finally:
            settings.reset("TTS_MODEL")
            window.window.destroy()


# ---------------------------------------------------------------- the real model (only when it is installed)

def test_the_real_maria_model_has_two_different_speakers():
    if not tts.maria_available():
        return                                                                  # not installed on this machine
    import struct
    import tempfile
    folder = tempfile.mkdtemp()
    peaks, lengths = {}, {}
    for mood in ("talk", "alarm"):
        model, speaker = tts.voice_target(mood)
        with Model("maria"):
            model, speaker = tts.voice_target(mood)
        path = os.path.join(folder, mood + ".wav")
        assert tts._generate_piper_wav("Watch out, zombie on your left!", path, tts.voice_style(mood), model, speaker)
        with wave.open(path, "rb") as wav:
            frames = wav.readframes(wav.getnframes())
            lengths[mood] = wav.getnframes() / wav.getframerate()
        samples = struct.unpack(f"<{len(frames) // 2}h", frames)
        peaks[mood] = max(max(samples), -min(samples))
        assert 0.8 < lengths[mood] < 8 and peaks[mood] > 1000                   # real speech, not silence
    assert tts._get_piper_voice(tts.MARIA_MODEL_PATH).config.speaker_id_map == {"normal": 0, "happy": 1, "sad": 2, "surprised": 3, "scared": 4, "screaming": 5}
    assert abs(lengths["talk"] - lengths["alarm"]) > 0.01 or peaks["talk"] != peaks["alarm"]   # the two speakers differ


def test_text_with_nothing_to_pronounce_is_skipped_quietly_not_logged_as_an_error():
    path = os.path.join(os.environ.get("TEMP", "."), "nothing_to_say.wav")
    with mock.patch.object(tts, "_get_piper_voice", side_effect=AssertionError("the model must not even be asked")),             mock.patch.object(tts, "logger") as log:
        for text in ("", "   ", "...", "!!!", "-", None):
            assert tts._generate_piper_wav(text, path, None) is False, repr(text)
    assert not log.error.called and not os.path.exists(path)                    # no error, no empty file left behind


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
