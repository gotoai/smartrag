"""`--exit-with-parent`: stop when the app that started this process has gone."""

from __future__ import annotations

import os
import threading


def stop_when_stdin_closes() -> None:
    """Interrupt the main thread, as Ctrl-C does, when stdin reaches end-of-file. A parent
    app holds the other end of the pipe, so it closes however the app ends.

    The pipe is watched through a private copy, and stdin becomes a pipe already at its
    end. On Windows a process started with this one's stdin blocks while it starts, for as
    long as a read of that pipe is pending; index tasks and embedding workers would."""
    import _thread

    try:
        parent = os.dup(0)  # not inherited by child processes
    except OSError:  # started without a stdin: nothing to watch
        return
    ended, end = os.pipe()
    os.close(end)
    os.dup2(ended, 0)
    os.close(ended)

    def watch() -> None:
        try:
            while os.read(parent, 4096):
                pass
        except OSError:
            pass
        _thread.interrupt_main()

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()
