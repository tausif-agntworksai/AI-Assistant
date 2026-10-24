"""Speaking the model's reply while it is still being written.

A reply used to be spoken only once the whole of it had arrived: the time to
generate every sentence was dead air before the first word. Now each sentence
is released the moment it is complete — spoken, and shown in the HUD — while
the model writes the next.

Two rules carry the design:

* **A sentence is released only when it is certainly over.** Its ending
  punctuation must be followed by whitespace *and* by the start of the next
  word, so "4.5" is never cut at its point while the "5" is still on its way.
  The first chunk is held until it is long enough to be worth a synthesis
  round trip, as `chunk_text` does for whole replies.
* **Speech yields to action.** If the model starts calling a tool, what it was
  saying stops there: the skill's own reply is the accurate account ("Opened
  Google Chrome"), the model's preamble only a prediction of it. Sentences
  already released finish playing; nothing held back is spoken.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
import uuid
from typing import Iterator

log = logging.getLogger(__name__)

#: Ending punctuation — including the Devanagari danda — then whitespace.
_BOUNDARY = re.compile(r"(?<=[.!?।])\s+|\n+")


class SentenceAssembler:
    """Turns a stream of text deltas into speakable chunks as they complete."""

    def __init__(self, first_min_chars: int = 24, first_max_chars: int = 160,
                 max_chars: int = 220) -> None:
        self.first_min_chars = first_min_chars
        self.first_max_chars = first_max_chars
        self.max_chars = max_chars
        self._buffer = ""
        self._released = 0

    def feed(self, delta: str) -> list[str]:
        """Add text; return every chunk that is now certainly complete."""
        self._buffer += delta
        out: list[str] = []
        while True:
            chunk = self._take()
            if chunk is None:
                return out
            out.append(chunk)

    def flush(self) -> list[str]:
        """The stream ended: whatever is left is the last chunk (or chunks)."""
        rest, self._buffer = self._buffer.strip(), ""
        out: list[str] = []
        while rest:
            cap = self._cap()
            cut = len(rest) if len(rest) <= cap else _soft_cut(rest, cap)
            out.append(rest[:cut].strip())
            rest = rest[cut:].strip()
            self._released += 1
        return out

    def _cap(self) -> int:
        return self.first_max_chars if self._released == 0 else self.max_chars

    def _take(self) -> str | None:
        text = self._buffer
        stripped = text.lstrip()
        offset = len(text) - len(stripped)
        # The first boundary that is followed by real text — certainly an end.
        for match in _BOUNDARY.finditer(stripped):
            if match.end() >= len(stripped):
                break  # nothing after it yet: it might still be "4." of "4.5"
            sentence = stripped[:match.start()].strip()
            if not sentence:
                continue
            if self._released == 0 and len(sentence) < self.first_min_chars:
                continue  # too short to be worth its own round trip; keep going
            self._buffer = text[offset + match.end():]
            self._released += 1
            return sentence
        # No boundary: cut a run-on sentence (Hindi often has no danda) at a
        # comma or a space once it passes the cap, rather than wait forever.
        cap = self._cap()
        if len(stripped) > cap:
            cut = _soft_cut(stripped, cap)
            self._buffer = text[offset + cut:]
            self._released += 1
            return stripped[:cut].strip()
        return None


def _soft_cut(text: str, cap: int) -> int:
    """Where to cut an over-long run: the last , ; : or space before the cap."""
    window = text[:cap]
    for marks in (",;:", " "):
        cut = max(window.rfind(mark) for mark in marks)
        if cut > cap // 3:
            return cut + 1
    return cap


class StreamedReply:
    """One streamed reply: fed by the model, drained by the speaking thread.

    `on_event` runs on the thread reading the model's stream; `sentences()` is
    consumed by the thread speaking. Everything that crosses between them goes
    through one queue, ended by `close()` or `cancel()`.
    """

    def __init__(self, language: str = "en", spoken: bool = True,
                 publish=None) -> None:
        from .bus import Event, bus
        from .voice import trim_stream

        self.reply_id = uuid.uuid4().hex[:12]
        self.language = language
        self.spoken = spoken
        self._publish = publish or (lambda **data: bus.publish(Event.REPLY_DELTA, **data))
        self._trim = trim_stream
        self._assembler = SentenceAssembler()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._parts: list[str] = []
        self._lock = threading.Lock()
        self._ended = False
        #: A tool call began: the model's own words stop here.
        self.yielded = False
        self.cancelled = False
        #: Set when the first sentence is released, with its monotonic time.
        self.first_release = threading.Event()
        self.first_release_at = 0.0
        self.first_text_at = 0.0
        #: The thread saying it, once one has been started.
        self.speech: threading.Thread | None = None

    # -- fed from the model's stream -------------------------------------------

    def on_event(self, event) -> None:
        """A `StreamEvent` from the provider: text to assemble, or a tool call."""
        if event.kind == "tool":
            self.yield_to_action()
            return
        if event.kind != "text" or not event.text:
            return
        with self._lock:
            if self._ended or self.yielded:
                return
            if not self.first_text_at:
                self.first_text_at = time.monotonic()
            for chunk in self._assembler.feed(event.text):
                self._release(chunk)

    def yield_to_action(self) -> None:
        """The model is acting: drop what is held, keep what was already said."""
        with self._lock:
            if not self.yielded:
                log.info("Reply yields to a tool call after %d sentence(s)", len(self._parts))
            self.yielded = True

    def close(self, flush: bool = True) -> None:
        """The stream is over: release the rest (unless `flush` is False), end the queue.

        `flush=False` is for a stream that broke or was refused part-way: what
        was held back is a fragment, and a fragment read aloud sounds like a
        malfunction. What was already released still plays.
        """
        with self._lock:
            if self._ended:
                return
            if flush and not self.yielded and not self.cancelled:
                for chunk in self._assembler.flush():
                    self._release(chunk)
            self._ended = True
        self._queue.put(None)

    def cancel(self) -> None:
        """Stopped: nothing more is released or spoken."""
        with self._lock:
            self.cancelled = True
            self._ended = True
        # Discard what the speaker hasn't picked up yet, then end it.
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        self._queue.put(None)

    def _release(self, chunk: str) -> None:
        text = self._trim(chunk, opening=not self._parts)
        if not text:
            return
        index = len(self._parts)
        self._parts.append(text)
        self._publish(reply_id=self.reply_id, index=index, text=text,
                      language=self.language, spoken=self.spoken)
        if not self.first_release.is_set():
            self.first_release_at = time.monotonic()
            self.first_release.set()
        self._queue.put(text)

    # -- drained by the speaking thread ------------------------------------------

    def sentences(self) -> Iterator[str]:
        while True:
            item = self._queue.get()
            if item is None or self.cancelled:
                return
            yield item

    @property
    def text(self) -> str:
        """Everything released so far — what the user heard or read."""
        with self._lock:
            return " ".join(self._parts)

    @property
    def released(self) -> int:
        with self._lock:
            return len(self._parts)
