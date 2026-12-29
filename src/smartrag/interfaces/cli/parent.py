"""`--exit-with-parent`: stop when the app that started this process has gone."""

from __future__ import annotations

import sys
import threading


def stop_when_stdin_closes() -> None:
    """Interrupt the main thread, as Ctrl-C does, when stdin reaches end-of-file. A parent
    app holds the other end of the pipe, so it closes however the app ends."""
    import _thread

    def watch() -> None:
        try:
            while sys.stdin.buffer.read(4096):
                pass
        except (OSError, ValueError):
            pass
        _thread.interrupt_main()

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()
