"""Subtitle caution logic for the screen text reader.

A Minecraft subtitle ("Zombie groans") is only a hint that something may be near. It is NOT a
sighting: only the detector seeing the mob on screen is certain. So:
  - only dangerous mobs are kept (sheep, doors, cows... are ignored),
  - the wording is always "may be near / heard, not seen",
  - the heard mob is remembered for a short time, so if the detector later sees it Maria can
    say "I told you".

This file has no persona or reply code. It only produces plain facts and short English hints.
"""
import time
from typing import Callable, Dict, Iterable, List, Optional

from core.mob_classes import THREAT_CLASSES, normalize_class

# How long a heard-but-not-seen mob is remembered (seconds). Start value from the spec: tune it.
HEARD_MEMORY_SECONDS = 25.0

# Seconds after the detector sees a mob during which hearing it again gives no new hint
# (it is in view: "heard, not seen" would be wrong).
SEEN_QUIET_SECONDS = 5.0

# Subtitle verbs that are not a danger sign ("Zombie dies"), and words after the mob name that
# make it a different creature ("Zombie Horse", "Skeleton Horse").
_HARMLESS_VERBS = {"dies", "hurts", "hurt", "death"}
_NOT_THE_MOB = ("horse",)

# Longest names first, so "zombie_villager groans" matches zombie_villager and not zombie.
_MOB_NAMES = sorted(THREAT_CLASSES, key=len, reverse=True)


def mob_from_subtitle(text: str) -> str:
    """'Zombie groans' -> 'zombie'. Returns '' when the subtitle is not about a dangerous mob."""
    words = normalize_class(text)
    for mob in _MOB_NAMES:
        if words == mob or words.startswith(mob + "_"):
            rest = words[len(mob):].strip("_").split("_")
            if rest and rest[0] in _NOT_THE_MOB:
                return ""                      # a zombie horse is not a zombie
            if rest and rest[-1] in _HARMLESS_VERBS:
                return ""                      # a mob dying or getting hurt is no warning
            return mob
    return ""


def _pretty(mob: str) -> str:
    return mob.replace("_", " ")


def heard_hint(mob: str, direction: str = "") -> str:
    """One careful sentence for the model. Never says the mob was seen."""
    where = f", to the {direction}" if direction in ("left", "right") else ""
    return f"a {_pretty(mob)} was HEARD, not seen{where}; it may be near"


class SubtitleMemory:
    """Remembers dangerous mobs that were heard, for the 'I told you' pay-off."""

    def __init__(self, ttl: float = HEARD_MEMORY_SECONDS,
                 now: Callable[[], float] = time.monotonic):
        self.ttl = ttl
        self._now = now
        self._heard: Dict[str, dict] = {}   # mob -> {"time", "direction", "told"}
        self._last_seen: Dict[str, float] = {}   # mob -> when the detector last saw it

    def _forget_old(self) -> None:
        t = self._now()
        for mob in [m for m, e in self._heard.items() if t - e["time"] > self.ttl]:
            del self._heard[mob]
        for mob in [m for m, ts in self._last_seen.items() if t - ts > SEEN_QUIET_SECONDS]:
            del self._last_seen[mob]

    def hear(self, mob: str, direction: str = "") -> str:
        """Record a heard mob and return the caution hint ('' if the mob is not dangerous)."""
        mob = normalize_class(mob)
        if mob not in THREAT_CLASSES:
            return ""
        self._forget_old()
        if mob in self._last_seen:
            return ""                          # it is in view right now: no "heard" hint
        # a new hearing starts a fresh entry, so a later sighting can be "told" again
        self._heard[mob] = {"time": self._now(), "direction": direction, "told": False}
        return heard_hint(mob, direction)

    def active_hints(self) -> List[str]:
        """Hints for everything still remembered and not yet seen (keeps Maria lightly cautious)."""
        self._forget_old()
        return [heard_hint(m, e["direction"]) for m, e in self._heard.items() if not e["told"]]

    def on_seen(self, seen_classes: Iterable[str]) -> List[str]:
        """Call with the classes the detector sees. For a mob heard earlier that is now seen,
        returns one 'I told you' line (once per heard entry)."""
        self._forget_old()
        lines = []
        for raw in seen_classes:
            mob = normalize_class(raw)
            self._last_seen[mob] = self._now()
            entry: Optional[dict] = self._heard.get(mob)
            if entry and not entry["told"]:
                entry["told"] = True
                ago = int(self._now() - entry["time"])
                lines.append(f"I told you: the {_pretty(mob)} was heard {ago} seconds ago "
                             f"and the detector now sees it")
        return lines
