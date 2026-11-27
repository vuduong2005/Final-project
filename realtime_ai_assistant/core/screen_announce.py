"""Say a line that came from the text on the game screen: voice, chat window and session report.

`main.py` hands `make_announcer(...)` to the AI handler. It gets a small dict for each line:
`response` (the text), `kind` ("heard", "death", "advancement"), `noticed_at` (when the screen text
was read) and `ready_at` (when the line was ready to be spoken)."""
import datetime
import logging
from typing import Callable, Dict

from core.tts import speak_in_thread

log = logging.getLogger("AssistantLogger")


def _line_mood() -> str:
    """The mood for a line that is not a danger warning: "auto" (the voice gives each sentence the mood
    its words fit). A copy of the app without that voice code would not know "auto" and her mouth would
    stay still, so it gets the ordinary "talk"."""
    try:
        from core.emotion import moods_for_parts  # noqa: F401  (only asking whether it is there)
    except ImportError:
        return "talk"
    return "auto"


def report_entry(result: Dict, now: datetime.datetime) -> str:
    wait = max(0.0, result["ready_at"] - result["noticed_at"])
    return (f"[{now.strftime('%H-%M-%S')}] SCREEN EVENT ({result['kind']})\n"
            f"  Maria said: \"{result['response']}\"\n"
            f"  Ready after: {wait:.2f}s (from reading the screen text to having the line)\n"
            + "-" * 70 + "\n\n")


def make_announcer(msg_queue, report_path: str,
                   speak: Callable = speak_in_thread) -> Callable[[Dict], None]:
    def announce(result: Dict) -> None:
        text = result["response"]
        danger = result["kind"] == "heard"      # a warning goes first and gets the alarmed face
        speak(text, mood="alarm" if danger else _line_mood(), urgent=danger,
              captured_at=result["noticed_at"])
        msg_queue.put(("AI", text))
        try:
            with open(report_path, "a", encoding="utf-8") as f:
                f.write(report_entry(result, datetime.datetime.now()))
        except OSError as e:
            log.error(f"Failed to log a screen event to the session report: {e}")
    return announce
