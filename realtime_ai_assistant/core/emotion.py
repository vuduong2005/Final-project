"""Which face Maria should show for a line she is about to say, read from its words.

    mood_for("Oh no, you lost all your diamonds...")   -> "sad"
    mood_for("Wait, what? Where did that come from?")  -> "stunned"
    mood_for("Wow, look at all those diamonds!")       -> "excited"
    mood_for("Seriously? Not the lava again.")         -> "annoyed"
    mood_for("Aww, thank you, that's so sweet!")       -> "blushing"
    mood_for("There's a cow over there.")              -> "talk"   (the ordinary talking face)

It only looks for clear phrases, so most lines stay "talk": a wrong face looks worse than the
normal one. English only. Danger warnings never come here; they always get the "alarm" face.
To teach it a new phrase, add it to the list of the face it belongs to (lower case).
"""
import re

# Each face: phrases that show it. Whole words only, so "sorry" does not match inside another word.
# Tuned on Maria's real lines from the game logs: she says "Seriously, that's fantastic!" (happy, not
# annoyed), "Aww, cute little pig" (not shy) and "Exploring, huh?" (not stunned), so those words
# alone do not count; only the clearer forms below do. Everyday game talk like "Come on, let's go",
# "How did the build go?", "Are you lost?" or "Thanks for asking" must also keep the normal face.
_PHRASES = {
    "sad": [
        "oh no", "i'm sorry", "im sorry", "i am sorry", "so sorry", "sorry about",
        "really sorry", "very sorry", "truly sorry", "sorry to hear", "sorry for your", "sorry,", "sorry!", "sorry.", "that's sad", "thats sad", "so sad",
        "you died", "you lost all", "you lost everything", "you lost your", "we lost", "lost everything",
        "lost all", "too bad", "what a shame", "that's a shame", "poor thing", "i miss you", "i'll miss you",
        "heartbreaking", "rest in peace", ":(",
    ],
    "stunned": [
        "wait, what", "wait what", "what just happened", "what was that", "no way!", "no way,",
        "how did you even", "i can't believe", "i cant believe", "where did that come from",
        "what?!", "huh? what", "whoa, wait",
    ],
    "excited": [
        "wow", "whoa", "amazing", "awesome", "incredible", "so cool", "that's cool", "yay",
        "you did it", "we did it", "nice job", "great job", "well done", "beautiful", "congrats",
        "congratulations", "so pretty",
    ],
    "annoyed": [
        "seriously?", "seriously?!", "ugh", "oh, come on", "come on!", "not again", "not this again",
        "for real?", "why would you", "stop that", "that's annoying", "so annoying", "hmph", "i told you so",
        "so mad", "so rude", "how rude", "that's rude", "being rude", "-_-",
    ],
    "blushing": [
        "thank you so much", "thanks so much", "aww, thank", "aww, thanks", "aww thanks", "you're sweet", "so sweet", "that's sweet", "you're kind",
        "so kind", "blush", "flattered", "embarrassing", "embarrassed", "you're the best",
        "love you", "you're cute", "glad you like",
    ],
}

# A "sorry" that is not sadness: telling someone not to be sorry, or a sentence that starts "Sorry, ..." because
# she did not hear or cannot help. "I'm so sorry, I couldn't ..." stays a real apology.
_NOT_SAD_SORRY = re.compile(
    r"\b(?:don't|do not|dont|never|not|no need to|no reason to)\s+(?:(?:have|need) to\s+)?(?:(?:be|feel|say)\s+)?(?:(?:so|that|too)\s+)?sorry"
    r"|(?:^|(?<=[.!?]))\s*sorry\b(?=\W*(?:pardon\b|what(?=\W*$|\s*\?| was that| did you (?:just )?say)|(?:can|could) you (?:say|repeat)"
    r"|i (?:did not|didn't|didnt|couldn't|could not) (?:catch|hear|understand)|i (?:can't|cannot|can not) (?:help|hear|understand)))")

# A "seriously?!" with plain praise right after it is happy surprise: "Seriously?! That's amazing!" Praise that runs
# on ("Amazing, you fell in again") is left as annoyed, and so is a line with another annoyed phrase.
_HAPPY_SERIOUSLY = re.compile(
    r"(?<![a-z])(?:seriously|for real)\?!?(?=\s*(?:(?:that's|that is|this is)\s+)?(?:(?:so|really|totally)\s+)?"
    r"(?:amazing|awesome|incredible|beautiful|so cool|so pretty)\s*(?:[.!]|$))")

# When two faces tie, the one earlier in this list wins (a sad line with "thanks" in it stays sad).
_PRIORITY = ("sad", "annoyed", "stunned", "blushing", "excited")


def _pattern(phrase: str) -> "re.Pattern":
    """Match the phrase on its own: not glued to letters before or after it."""
    return re.compile(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])")


_PATTERNS = {face: [_pattern(p) for p in phrases] for face, phrases in _PHRASES.items()}
# "Aww" about something the player did for her is shy: "Aww, you built that for me!", "Aww, you made me a house!",
# "Aww, you remembered!". "Aww" about an animal, or "Aww, wait for me!", keeps the normal face.
_PATTERNS["blushing"].append(re.compile(
    r"(?<![a-z])aw+(?![a-z])[,!. ]+(?:you (?:built|made|got|brought|picked|saved|crafted|planted|did)\b"
    r"[^.!?]*\bfor me\b|you (?:built|made|got|gave|brought|picked|saved|crafted) me\b|you remembered\b)"))


def mood_for(text: str) -> str:
    """The face for this line: one of "sad", "stunned", "excited", "annoyed", "blushing",
    or "talk" when no face clearly fits."""
    if not text:
        return "talk"
    lowered = text.lower().replace("’", "'")          # curly apostrophes from the model count too
    lowered = re.sub(r"oh no(?=[\s,]+(no )?(worries|problem))", "", lowered)   # "oh no worries" is not sad
    lowered = lowered.replace("you lost your way", "")                         # a question about the way, not a loss
    lowered = _NOT_SAD_SORRY.sub(" ", lowered)                                # "don't be sorry", "sorry, what?" are not sad
    lowered = _HAPPY_SERIOUSLY.sub(" ", lowered)                              # "seriously?! that's amazing!" is not annoyed
    scores = {face: sum(1 for pattern in patterns if pattern.search(lowered))
              for face, patterns in _PATTERNS.items()}
    best = max(scores.values())
    if best == 0:
        return "talk"
    return next(face for face in _PRIORITY if scores[face] == best)


def moods_for_parts(parts: list) -> list:
    """One mood for each part of a line (its sentences, in order). A part with no clear emotion is "talk".

        moods_for_parts(["Oh no, you lost it.", "Let's go back."])        -> ["sad", "talk"]
        moods_for_parts(["Oh my gosh, seriously?!", "That's amazing!"])   -> ["excited", "excited"]
    """
    moods = [mood_for(part) for part in parts]
    for index in range(len(parts)):
        if moods[index] != "annoyed":
            continue
        if _is_good_news(parts, index) or (index + 1 < len(parts) and _is_happy_surprise(parts[index], parts[index + 1])):
            moods[index] = "excited"
    return moods


# A "seriously?!" about a find or a gift is happy: "Lapis! Seriously?!", "Seriously?! You made me a cake?". The
# treasure or gift has to be in that sentence or the one right before or after it, with no complaint among them.
_SERIOUSLY = re.compile(r"(?<![a-z])(?:seriously|for real)\?!?")
_GOOD_NEWS = re.compile(
    r"\b(?:diamonds?|gold(?:en)?|emeralds?|lapis|redstone|iron|coal|netherite|treasure|cakes?|cookies?)\b"
    r"|\byou (?:made|built|got|brought|gave|baked|crafted|picked|saved) me\b"
    r"|\byou (?:made|built|got|brought|baked|crafted|picked|saved|did) [^.!?]*\bfor me\b"
    r"|\b(?:cake|flowers?|present|gift) for me\b")
_COMPLAINT = re.compile(
    r"\b(?:ugh|don't|dont|do not|stop|not again|never|lost|lose|wasted|dare|rude|crime|terrible|lava|died)\b")


def _is_good_news(parts: list, index: int) -> bool:
    """True when parts[index] only sounds annoyed because of a "seriously?!" said about a find or a gift."""
    own = parts[index].lower().replace("’", "'")
    if mood_for(_SERIOUSLY.sub(" ", own)) in ("annoyed", "sad"):    # another annoyed phrase keeps it annoyed
        return False
    sentences = [(number, sentence)
                 for number in (index - 1, index, index + 1) if 0 <= number < len(parts)
                 for sentence in re.split(r"(?<=[.!?])\s+", parts[number].lower().replace("’", "'"))]
    for position, (number, sentence) in enumerate(sentences):
        if number == index and _SERIOUSLY.search(sentence):
            nearby = " ".join(s for _, s in sentences[max(0, position - 1):position + 2])
            if _GOOD_NEWS.search(nearby) and not _COMPLAINT.search(nearby):
                return True
    return False


def _is_happy_surprise(first: str, second: str) -> bool:
    """True when `first` only sounds annoyed because of a "seriously?!" that the praise starting `second` turns happy."""
    pair = (first + " " + second).lower().replace("’", "'")
    match = _HAPPY_SERIOUSLY.search(pair)
    if not match or match.start() >= len(first):
        return False
    without = pair[:match.start()] + " " + pair[match.end():len(first)]
    return mood_for(without) not in ("annoyed", "sad")          # another annoyed phrase keeps it annoyed
