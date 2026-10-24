"""What the user asked Jarvis to remember — kept encrypted, and theirs to delete.

`context.TurnMemory` holds what was *just* said, for five minutes, and is never
written down. This is the other kind: "remember that my sister's name is
Sana", meant to hold next week. Three rules shape it, all about trust:

**Only on request.** A fact is stored when the user asks — "remember that…",
"yaad rakhna ki…" — never inferred from conversation. The capability is its
own consent switch, off by default.

**Shared only when it matters.** A fact goes to the language model only when
it shares words with what is being asked, so a question about the weather
does not carry the user's family details to a third party. Up to eight facts,
800 characters.

**Theirs, and private.** Facts are kept per signed-in account, encrypted with
the Windows account's own key (DPAPI — the same protection the desktop app
gives the user's API keys). Where that isn't available nothing is written:
facts last until the engine stops, and the reply says so. Every fact can be
seen and deleted from the HUD's Memory tab.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import paths

log = logging.getLogger(__name__)

MAX_FACTS = 200
MAX_CHARS = 300
CONTEXT_FACTS = 8
CONTEXT_CHARS = 800

#: How alike two words must be to count as the same word: "sister" and
#: "sisters" (92), "behen" and "bahen" (80) — Whisper spells Hindi loosely.
_WORD_MATCH = 80


@dataclass
class Fact:
    id: str
    text: str
    category: str = "general"
    created: float = 0.0
    source: str = "voice"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- encryption --------------------------------------------------------------


def _protect(data: bytes) -> bytes | None:
    """Encrypt with the Windows account's key, or None where that's impossible."""
    try:
        import win32crypt

        return win32crypt.CryptProtectData(data, "Jarvis memory", None, None, None, 0)
    except Exception as exc:  # noqa: BLE001 - no DPAPI: refuse to write plaintext
        log.debug("DPAPI unavailable: %s", exc)
        return None


def _unprotect(blob: bytes) -> bytes | None:
    try:
        import win32crypt

        return win32crypt.CryptUnprotectData(blob, None, None, None, 0)[1]
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not decrypt the memory file (%s) — starting empty", exc)
        return None


def _can_encrypt() -> bool:
    return _protect(b"probe") is not None


# --- matching ----------------------------------------------------------------


def words(text: str) -> set[str]:
    """The words of a sentence that carry meaning, in the router's spelling.

    Reuses the command language's own normalisation, so Devanagari and
    romanised Hindi meet on one spelling, and its stopwords, so "ka", "hai"
    and "the" never count as a match.
    """
    from .nlu.normalize import normalize
    from .nlu.rules import _content_words

    return {w for w in _content_words(normalize(text)) if len(w) > 2}


def _overlap(asked: set[str], fact: set[str]) -> int:
    if not asked or not fact:
        return 0
    from rapidfuzz import fuzz

    return sum(1 for a in asked if any(a == f or fuzz.ratio(a, f) >= _WORD_MATCH for f in fact))


# --- the store ---------------------------------------------------------------


def _account_slug(account: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]", "", account or "")
    return slug or "local"


class MemoryStore:
    """Facts for one account at a time, loaded on first use."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = directory
        self._lock = threading.RLock()
        self._account = ""
        self._facts: list[Fact] | None = None
        #: False when nothing can be written (no encryption on this machine).
        self.persistent = True

    # -- which account ------------------------------------------------------

    @staticmethod
    def _current_account() -> str:
        from .security import session

        return session.uid or "local"

    def _path(self, account: str) -> Path:
        return (self._directory or paths.STORE_DIR) / f"memory-{_account_slug(account)}.bin"

    def _ensure(self) -> list[Fact]:
        account = self._current_account()
        with self._lock:
            if self._facts is not None and account == self._account:
                return self._facts
            self._account = account
            self._facts = self._load(account)
            return self._facts

    def drop_cache(self) -> None:
        """Forget what is loaded — on sign-out, so nothing lingers in memory."""
        with self._lock:
            self._facts = None
            self._account = ""

    # -- disk ---------------------------------------------------------------

    def _load(self, account: str) -> list[Fact]:
        self.persistent = _can_encrypt()
        path = self._path(account)
        if not self.persistent or not path.exists():
            return []
        raw = _unprotect(path.read_bytes())
        if raw is None:
            return []
        try:
            rows = json.loads(raw.decode("utf-8"))
            return [Fact(**{k: row[k] for k in ("id", "text", "category", "created", "source")
                            if k in row}) for row in rows if row.get("text")]
        except (ValueError, TypeError) as exc:
            log.warning("Memory file unreadable (%s) — starting empty", exc)
            return []

    def _save(self) -> None:
        if not self.persistent or self._facts is None:
            return
        blob = _protect(json.dumps([f.as_dict() for f in self._facts],
                                   ensure_ascii=False).encode("utf-8"))
        if blob is None:
            self.persistent = False
            return
        path = self._path(self._account)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".bin.tmp")
            tmp.write_bytes(blob)
            tmp.replace(path)  # atomic: a crash mid-write can't corrupt the file
        except OSError as exc:
            log.error("Could not save memory: %s", exc)

    # -- reading ------------------------------------------------------------

    def all(self) -> list[Fact]:
        """Every fact, newest first."""
        with self._lock:
            return sorted(self._ensure(), key=lambda f: f.created, reverse=True)

    def find(self, query: str, limit: int = 5) -> list[Fact]:
        """Facts sharing the most words with `query`, best first; ties by recency."""
        asked = words(query)
        with self._lock:
            scored = [(_overlap(asked, words(f.text)), f) for f in self._ensure()]
        scored = [(s, f) for s, f in scored if s > 0]
        scored.sort(key=lambda sf: (sf[0], sf[1].created), reverse=True)
        return [f for _, f in scored[:limit]]

    def relevant(self, utterance: str, limit: int = CONTEXT_FACTS,
                 max_chars: int = CONTEXT_CHARS) -> list[Fact]:
        """What to tell the model for this utterance — only facts it touches."""
        picked: list[Fact] = []
        used = 0
        for fact in self.find(utterance, limit=limit):
            if used + len(fact.text) > max_chars:
                break
            picked.append(fact)
            used += len(fact.text)
        return picked

    # -- writing ------------------------------------------------------------

    def add(self, text: str, category: str = "general", source: str = "voice") -> Fact:
        """Store a fact. The same fact twice is kept once."""
        clean = " ".join((text or "").split())[:MAX_CHARS]
        if not clean:
            raise ValueError("nothing to remember")
        with self._lock:
            facts = self._ensure()
            for fact in facts:
                if fact.text.casefold() == clean.casefold():
                    return fact
            fact = Fact(id=uuid.uuid4().hex[:12], text=clean,
                        category=(category or "general").strip()[:40] or "general",
                        created=time.time(), source=source)
            facts.append(fact)
            if len(facts) > MAX_FACTS:
                facts.sort(key=lambda f: f.created)
                del facts[: len(facts) - MAX_FACTS]
            self._save()
            return fact

    def delete(self, fact_id: str) -> bool:
        with self._lock:
            facts = self._ensure()
            remaining = [f for f in facts if f.id != fact_id]
            if len(remaining) == len(facts):
                return False
            facts[:] = remaining
            self._save()
            return True

    def clear(self) -> int:
        with self._lock:
            facts = self._ensure()
            count = len(facts)
            facts.clear()
            self._save()
            return count


memory = MemoryStore()
