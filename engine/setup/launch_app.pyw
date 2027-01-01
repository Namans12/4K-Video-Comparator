"""Stable shortcut target; install location never depends on the working folder."""
from pathlib import Path
import ctypes
import sys
import webbrowser

# The shortcut runs the private pythonw.exe without -B: never write __pycache__
# beside the installed launcher files (the backend child gets its own -I -B).
sys.dont_write_bytecode = True
# -I omits script directories; add only our stable, explicitly selected directory.
sys.path.insert(0, str(Path(__file__).absolute().parent))
from app_launcher import install_from_launcher, launch


def dialog(message):
    ctypes.windll.user32.MessageBoxW(None, message, "VideoSuite", 0x40)


if __name__ == "__main__":
    sys.exit(launch(install_from_launcher(Path(__file__)), open_browser=webbrowser.open, dialog=dialog))
