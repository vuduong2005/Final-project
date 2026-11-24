"""Try the screen text reader window on its own, without starting Maria.

    venv\\Scripts\\python.exe run_screen_text_window.py          (then press Ctrl+Alt+W)
    venv\\Scripts\\python.exe run_screen_text_window.py --show   (open it straight away)

Start Minecraft first (the same way you play: window or fullscreen). The window reads the game
picture a few times a second, only while it is shown, and lists what it reads per box.
Ctrl+C in this console closes it.
"""
import logging
import sys
import tkinter as tk


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    root = tk.Tk()
    root.withdraw()                                  # no empty main window, only the reader window
    from ui.screen_text_window import ScreenTextWindow
    from core.screen_text_monitor import ReadLog
    read_log = ReadLog()                             # saves what was read + pictures in logs/
    # For this test tool the window shows up in the player's own screenshots (Win+Shift+S, Print
    # Screen); pass --hide-from-screenshots to keep it out of them like Maria's other windows.
    window = ScreenTextWindow(root, read_log=read_log,
                              show_in_screenshots="--hide-from-screenshots" not in sys.argv)
    print(f"Saving the record of this test to: {read_log.folder}")
    if "--show" in sys.argv:
        window.show()
    print("Screen text reader window ready. Press Ctrl+Alt+W to show or hide it. Ctrl+C here to quit.")
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        window.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
