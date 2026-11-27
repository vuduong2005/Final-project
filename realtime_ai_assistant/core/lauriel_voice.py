"""Lauriel's voice recipe: which speaker, which pauses and how a line is cut up and cleaned.

All of this was chosen by ear in listening tests (see E:\\maria_voice_training\\lauriel\\VOICE_RECIPE.md).
The Piper in this app has no pause option, so the pauses are made here: a line is cut into pieces (sentences, or
clauses at commas), each piece is spoken on its own and silence is put between them.

    recipe_for("excited")                      -> the happy_75 speaker, 0.15 s after a comma, 0.40 s after a sentence
    split_pieces("Yes, we did it! Thanks.", r) -> [("Yes, we did it!", 0.4), ("Thanks.", 0.0)]

Nothing here plays sound or reads settings; core/tts.py does that.
"""
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

SILENT_END_FRACTION = 0.004      # the end of a piece is cut only where it is quieter than this share of its peak
KEEP_AFTER_LAST_SOUND = 0.12     # seconds kept after the last sound of a piece, so a soft word ending is not cut
GATE_DB = -42.0                  # parts quieter than this (against the loud speech) are pauses...
GATE_FLOOR = 0.08                # ...turned down to this share of their level
GATE_HOLD = 0.15                 # seconds the gate stays open after a loud sound (so "sorry" keeps its soft end)
GATE_LEAD = 0.03                 # seconds it opens before a sound
MIN_WORDS_PER_CLAUSE = 3         # a shorter clause ("Wait,") is joined to the next one: said alone it comes out too strong

# Fixes for the model's word endings and short sentences, each chosen by ear. The values are switches for listening tests.
TEXT_FIXES = True                # join short sentences and soften the final "?" / "!" (see split_pieces)
JOIN_MAX_WORDS = 2               # a sentence of this many words or fewer joins the next one (see join_short_sentences)
JOIN_LAST_WORD = True            # a last one-word sentence joins the one before it
ENDING_MARKS = "?!"              # a piece ending in one of these gets ENDING_INSERT before it (see question_end_fix)
ENDING_INSERT = ","
TAIL_WORDS = ", you know!"       # spoken after an exclamation and cut off again (see with_spoken_tail); "" = off
TAIL_MIN_WORDS = 2               # a piece needs at least this many words to get the spoken tail ("That's amazing!"; not "Run!")
TAIL_MIN_SECONDS = 0.25          # the sound of the tail words lasts at least this long at speed 1.0...
TAIL_MAX_SECONDS = 1.0           # ...and at most this long
TAIL_LONG_PAUSE = 0.06           # a pause this long (speed 1.0) is between real words: never cut further back than it
RELEASE_MS = 150                 # > 0: every piece gets a fade-out this long in place of its last quiet sound (see add_release)

# "Aww": the pronunciation step reads it "aw-wuh", while "Aw" comes out clean. A piece that starts "Aw, ..." also
# gets its "Aw" from a second, slower take. Picked by ear on 2026-11-27, with the blushing recipe.
AW_SLOWER = 1.3                  # how much longer the "Aw" is than at normal speed
AW_TRIES = 3                     # tries to get a clear pause after "Aw" in both takes; then the normal take is used
AW_PAUSE_EARLIEST = 0.1          # the pause after "Aw" starts between these seconds into a take...
AW_PAUSE_LATEST = 1.2            # ...anything else is some other pause
AW_PAUSE_KEEP = 0.04             # seconds of that pause kept on each side of the join

_LONG_AW = re.compile(r"\b([Aa])w{2,}\b")
_STARTS_WITH_AW = re.compile(r"^\s*[Aa]w,\s+\w")

_SHORT_FORM_AT_END = re.compile(r"\b(?:(?i:e\.g|i\.e|mr|mrs|dr|vs)|Ms)\.$")


@dataclass(frozen=True)
class Recipe:
    speaker: str                         # name in lauriel.onnx.json
    fallback: str                        # used when the model file has no blended speaker of that name
    comma: float                         # seconds of silence after a comma (only when clauses is True)
    dot: float                           # seconds of silence after a sentence
    clauses: bool                        # cut at commas too
    noise: Optional[Tuple[float, float]] = None    # (noise_scale, noise_w) for this mood, or None: the voice's own numbers


_TALK = Recipe("normal", "normal", 0.0, 0.40, False)
# mood (Maria's face, core/emotion.py) -> recipe. "alarm" is a danger warning; unknown moods speak like "talk".
RECIPES = {
    "talk": _TALK,
    "alarm": Recipe("scared_60", "scared", 0.0, 0.40, False),              # the whole sentence in one piece (it ends naturally)
    "excited": Recipe("happy_75", "happy", 0.15, 0.40, True),
    "blushing": Recipe("happy_50", "happy", 0.15, 0.40, True),
    "annoyed": Recipe("angry_75", "angry", 0.25, 0.55, True),
    "sad": Recipe("sad", "sad", 0.20, 0.40, True, (0.85, 1.1)),
    "stunned": Recipe("surprised_40", "normal", 0.20, 0.55, True),          # surprise: 40% surprised, 60% calm speaker (picked by ear)
}


def recipe_for(mood: str) -> Recipe:
    return RECIPES.get(mood, _TALK)


def speaker_name_in(speaker_ids, recipe: Recipe) -> str:
    """The recipe's speaker if this model has it, else its plain base speaker."""
    return recipe.speaker if recipe.speaker in speaker_ids else recipe.fallback


def split_sentences(text: str) -> List[str]:
    """The sentences of a line. A full stop after a short form ("e.g. a pickaxe", "Mr. Steve") does not end one."""
    out: List[str] = []
    for part in re.split(r"(?<=[.!?])\s+", " ".join((text or "").split())):
        if out and _SHORT_FORM_AT_END.search(out[-1]):
            out[-1] += " " + part
        elif re.search(r"\w", part):
            out.append(part)
    return out


def _lower_first(text: str) -> str:
    """The text as it reads in the middle of a sentence. Only an ordinary capitalised word loses its capital: "I", "I'm",
    "HP" and "TNT" stay as they are, because the voice says "hP" differently."""
    if text[:1] == "A" and text[1:2] == " ":                     # the word "A"
        return "a" + text[1:]
    if text[1:2].islower():
        return text[:1].lower() + text[1:]
    return text


def join_short_sentences(sentences: List[str]) -> List[str]:
    """A sentence of JOIN_MAX_WORDS words or fewer joins the next one: "Seriously?! You are going for armor?" becomes
    "Seriously, you are going ...". Measured on the model: "Seriously?!" alone starts with an S stretched over 1 to 2
    seconds, while "Seriously," is steady (about 0.15 s); "Wait, what?" alone comes out far too strong.
    A last sentence of one word joins the one before ("... behind you, run!"): said alone it is cut off hard."""
    out: List[str] = []
    carry = ""
    for index, sentence in enumerate(sentences):
        if carry:
            sentence = carry + ", " + _lower_first(sentence)
            carry = ""
        if len(sentence.split()) <= JOIN_MAX_WORDS and index < len(sentences) - 1:
            carry = re.sub(r"[.!?]+$", "", sentence)
            continue
        out.append(sentence)
    if JOIN_LAST_WORD and len(out) > 1 and len(out[-1].split()) == 1:
        last = out.pop()
        out[-1] = re.sub(r"[.!?]+$", "", out[-1]) + ", " + _lower_first(last)
    return out


def question_end_fix(piece: str) -> str:
    """A piece ending in '?' ("... sounds amazing?") is cut off hard by the model: its last sound is still loud when the
    audio stops. Putting a comma before the question mark ("amazing,?") makes it end with a natural fade (measured:
    last 20 ms 5 dB below the peak without it, about 60 dB below with it)."""
    if len(piece.split()) < MIN_WORDS_PER_CLAUSE:
        return piece
    marks = re.escape(ENDING_MARKS)
    return re.sub(r"(?<![,\s])([" + marks + r"]+)$", lambda m: ENDING_INSERT + m.group(1), piece)


def split_pieces(text: str, recipe: Recipe) -> List[Tuple[str, float]]:
    """[(piece of the line, seconds of silence after it)]; the last piece has 0. Text without a final full stop is kept."""
    pieces: List[Tuple[str, float]] = []
    sentences = split_sentences(text)
    if TEXT_FIXES:
        sentences = join_short_sentences(sentences)
    for si, sentence in enumerate(sentences):
        clauses = re.split(r"(?<=,)\s+", sentence) if recipe.clauses else [sentence]
        merged: List[str] = []
        carry = ""
        for index, clause in enumerate(clauses):     # a clause of fewer than 3 words is joined to the next one
            clause = (carry + " " + clause).strip() if carry else clause
            carry = ""
            if len(clause.split()) < MIN_WORDS_PER_CLAUSE and index < len(clauses) - 1:
                carry = clause
                continue
            merged.append(clause)
        if carry:
            merged.append(carry)
        if len(merged) > 1 and len(merged[-1].split()) < MIN_WORDS_PER_CLAUSE and merged[-2].endswith(","):
            last = merged.pop()                       # a short last clause ("run!") joins the one before
            merged[-1] += " " + last
        for ci, clause in enumerate(merged):
            last_clause = ci == len(merged) - 1
            if TEXT_FIXES:
                clause = question_end_fix(clause)
            pieces.append((clause, (recipe.dot if si < len(sentences) - 1 else 0.0) if last_clause else recipe.comma))
    return pieces


def _word_count(text: str) -> int:
    return len(re.findall(r"\S*\w\S*", text))                   # a lone "," or "!" is not a word


def sentence_groups(text: str) -> List[Tuple[str, str]]:
    """[(sentence as it will be spoken, the original words it came from)]. Joining short sentences changes the
    punctuation ("Seriously?! You..." becomes "Seriously, you..."), so a mood has to be read from the originals."""
    originals = split_sentences(text)
    spoken = join_short_sentences(originals) if TEXT_FIXES else originals
    groups: List[Tuple[str, str]] = []
    index = 0
    for sentence in spoken:
        taken: List[str] = []
        words = 0
        while index < len(originals) and words < _word_count(sentence):   # joining keeps every word
            taken.append(originals[index])
            words += _word_count(originals[index])
            index += 1
        groups.append((sentence, " ".join(taken)))
    return groups


def split_mood_pieces(text: str, moods_of) -> List[Tuple[str, float, str]]:
    """Like split_pieces, but each sentence follows the recipe of its own mood: [(piece, silence after it, mood)].
    `moods_of` takes the list of original sentences and returns one mood for each (core/emotion.moods_for_parts).
    Between two sentences the pause is the sentence pause; when their moods differ, the longer of the two."""
    groups = sentence_groups(text)
    moods = moods_of([original for _, original in groups])
    pieces: List[Tuple[str, float, str]] = []
    for index, ((sentence, _), mood) in enumerate(zip(groups, moods)):
        recipe = recipe_for(mood)
        own = [(piece, pause, mood) for piece, pause in split_pieces(sentence, recipe)]
        if own and index < len(groups) - 1:
            pause = max(recipe.dot, recipe_for(moods[index + 1]).dot)
            own[-1] = (own[-1][0], pause, mood)
        pieces.extend(own)
    return pieces


def respell_aw(piece: str) -> str:
    """The text to speak: "Aww" and "Awww" become "Aw". Only for the voice; moods are read from the written line."""
    return _LONG_AW.sub(r"\1w", piece)


def starts_with_aw(piece: str) -> bool:
    """True for a piece that starts "Aw," and goes on with more words: it gets the longer "Aw"."""
    return bool(_STARTS_WITH_AW.match(piece))


def aw_pause(samples, sample_rate: int) -> Optional[Tuple[int, int]]:
    """(sample where "Aw" stops, sample where the next sound starts): the first pause of a take, measured in 10 ms
    steps as at least 30 ms quieter than -35 dB of the loudest step, with sound before and after it. None when there is
    no such pause or it does not start where the end of "Aw" can be."""
    import numpy as np
    step = max(1, sample_rate // 100)
    levels = np.array([np.sqrt(np.mean(samples[i:i + step] ** 2)) for i in range(0, len(samples) - step, step)])
    if len(levels) == 0 or levels.max() <= 0:
        return None
    loud = 20.0 * np.log10(np.maximum(levels, 1e-9) / levels.max()) > -35.0
    index = int(np.argmax(loud))                                 # the first sound
    while index < len(loud):
        if loud[index]:
            index += 1
            continue
        end = index
        while end < len(loud) and not loud[end]:
            end += 1
        if end - index >= 3 and end < len(loud):
            starts_at = index * step / sample_rate
            return (index * step, end * step) if AW_PAUSE_EARLIEST < starts_at < AW_PAUSE_LATEST else None
        index = end
    return None


def join_aw(slow, normal, sample_rate: int, slow_pause: Tuple[int, int], normal_pause: Tuple[int, int]):
    """The "Aw" of the slow take followed by everything after the pause of the normal take."""
    import numpy as np
    keep = int(sample_rate * AW_PAUSE_KEEP)
    return np.concatenate([slow[: slow_pause[0] + keep],
                           normal[max(normal_pause[1] - keep, normal_pause[0] + keep):]])


def trim_silent_end(samples, sample_rate: int):
    """Cut a piece's end where it is really silent (keeping a little after the last sound), never into a word."""
    import numpy as np
    loud = np.where(np.abs(samples) > np.abs(samples).max() * SILENT_END_FRACTION)[0] if len(samples) else []
    if len(loud) == 0:
        return samples
    return samples[: min(len(samples), int(loud[-1]) + int(sample_rate * KEEP_AFTER_LAST_SOUND))]


def gate_hold(samples, sample_rate: int, threshold_db: float = GATE_DB, floor: float = GATE_FLOOR, window: float = 0.02):
    """Turn the quiet parts (hiss in the pauses and before the first word) down to `floor` of their level, smoothly.
    The gate stays open GATE_HOLD seconds after a loud sound and opens GATE_LEAD seconds early, so the soft end of a
    word is kept. Very short input (under about 30 ms) is returned as it is: it is too short to measure."""
    import numpy as np
    n = max(1, int(sample_rate * window))
    k = max(1, int(sample_rate * 0.03))                           # smoothing length (30 ms: no clicks)
    if len(samples) < max(n, k):
        return samples
    envelope = np.sqrt(np.convolve(samples ** 2, np.ones(n) / n, mode="same") + 1e-12)
    is_open = (envelope >= np.percentile(envelope, 99) * 10.0 ** (threshold_db / 20.0)).astype(float)
    hold, lead = max(1, int(sample_rate * GATE_HOLD)), max(1, int(sample_rate * GATE_LEAD))
    is_open = np.convolve(is_open, np.ones(hold), "full")[: len(samples)] > 0                          # stays open after the sound
    is_open = np.convolve(is_open[::-1].astype(float), np.ones(lead), "full")[: len(samples)][::-1] > 0  # opens just before it
    gain = np.where(is_open, 1.0, floor)
    return samples * np.convolve(gain, np.ones(k) / k, mode="same")


def add_release(samples, sample_rate: int, release_ms: float = 0.0, loud_db: float = -30.0):
    """Give a piece a natural end: the model stops the last sound after only 40 to 60 ms of fade ("amazing", "lapis"
    sound cut off). The last 50 ms of the loud part are repeated with smooth joins and a falling level (about 12 dB per
    repeat), so the sound dies away over `release_ms` instead of stopping. 0 = unchanged.
    Whatever followed the loud part (quieter than `loud_db`, including what trim_silent_end kept) is replaced by this
    fade. That is the sound picked by ear."""
    import numpy as np
    if release_ms <= 0 or len(samples) < int(sample_rate * 0.2):
        return samples
    k = max(1, int(sample_rate * 0.01))
    envelope = np.sqrt(np.convolve(samples ** 2, np.ones(k) / k, mode="same"))
    loud = np.where(envelope > envelope.max() * 10.0 ** (loud_db / 20.0))[0]
    if len(loud) == 0:
        return samples
    end = int(loud[-1])
    seg_len = int(sample_rate * 0.05)
    if end < seg_len:
        return samples
    segment = samples[end - seg_len:end].copy()
    fade = int(sample_rate * 0.012)
    window = np.ones(seg_len)
    window[:fade] = np.linspace(0, 1, fade)
    window[-fade:] = np.linspace(1, 0, fade)
    out = samples[:end].copy()
    repeats = max(1, int(round(release_ms / 50.0)))
    for r in range(1, repeats + 1):
        piece = segment * window * 10.0 ** (-12.0 * r / 20.0)
        tail = np.zeros(len(out) + seg_len - fade)
        tail[:len(out)] = out
        tail[len(out) - fade:len(out) - fade + seg_len] += piece       # overlap the join so there is no click
        out = tail
    return out


def with_spoken_tail(piece: str) -> str:
    """The text to speak for a piece that ends in '!': the model cuts the last word short whenever it is the last thing
    it says ("amazing!"), but says it fully when more words follow ("amazing, you know!": heard by ear). The extra words
    are cut away again by cut_spoken_tail. Pieces that do not end in '!' (or with TAIL_WORDS = "") are returned as they
    are, and so is a question ("Are you serious?!"): the tail would take its question sound away."""
    ending = re.search(r"[,?!\s]*$", piece).group()
    if TAIL_WORDS and "!" in ending and "?" not in ending and len(piece.split()) >= TAIL_MIN_WORDS:
        return piece[: len(piece) - len(ending)] + TAIL_WORDS
    return piece


def cut_spoken_tail(samples, sample_rate: int, slowness: float = 1.0, keep: float = 0.04):
    """Cut the extra words (TAIL_WORDS) off the end of a spoken piece: at the last pause (quieter than -35 dB for at
    least 20 ms) that has a tail's worth of sound after it. `slowness` is Piper's length_scale (2.0 = half speed); the
    tail lasts that much longer. Returns the shortened samples, or None when there is no safe place to cut (the caller
    then speaks the piece without the extra words)."""
    import numpy as np
    min_tail, max_tail = TAIL_MIN_SECONDS * slowness, TAIL_MAX_SECONDS * slowness
    step = max(1, int(sample_rate * 0.01))
    if len(samples) < step * 10:
        return None
    envelope = np.array([np.sqrt(np.mean(samples[i:i + step] ** 2)) for i in range(0, len(samples) - step, step)])
    if envelope.max() <= 0:
        return None
    loud = 20.0 * np.log10(np.maximum(envelope, 1e-9) / envelope.max()) > -35.0
    last_loud = len(loud) - 1
    while last_loud > 0 and not loud[last_loud]:
        last_loud -= 1
    i = last_loud
    while i > 0:
        while i > 0 and loud[i]:
            i -= 1                                        # walk back through the sound...
        gap_end = i
        while i > 0 and not loud[i]:
            i -= 1                                        # ...then through the pause before it
        gap_start = i + 1
        after = (last_loud - gap_end) * 0.01
        if after > max_tail:
            return None
        pause = (gap_end - gap_start + 1) * 0.01
        if pause >= 0.02 and after >= min_tail:
            return samples[: (gap_start * step) + int(sample_rate * keep)]
        if pause >= TAIL_LONG_PAUSE * slowness:
            return None                                   # a real pause with too little after it: further back are real words
    return None
