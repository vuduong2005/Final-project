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
        "oh no", "i'm sorry", "im sorry", "so sorry", "sorry about", "that's sad", "thats sad", "so sad",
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

# When two faces tie, the one earlier in this list wins (a sad line with "thanks" in it stays sad).
_PRIORITY = ("sad", "annoyed", "stunned", "blushing", "excited")


def _pattern(phrase: str) -> "re.Pattern":
    """Match the phrase on its own: not glued to letters before or after it."""
    return re.compile(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])")


_PATTERNS = {face: [_pattern(p) for p in phrases] for face, phrases in _PHRASES.items()}


def mood_for(text: str) -> str:
    """The face for this line: one of "sad", "stunned", "excited", "annoyed", "blushing",
    or "talk" when no face clearly fits."""
    if not text:
        return "talk"
    lowered = text.lower().replace("’", "'")          # curly apostrophes from the model count too
    lowered = re.sub(r"oh no(?=[\s,]+(no )?(worries|problem))", "", lowered)   # "oh no worries" is not sad
    lowered = lowered.replace("you lost your way", "")                         # a question about the way, not a loss
    scores = {face: sum(1 for pattern in patterns if pattern.search(lowered))
              for face, patterns in _PATTERNS.items()}
    best = max(scores.values())
    if best == 0:
        return "talk"
    return next(face for face in _PRIORITY if scores[face] == best)
