"""Remembering what the user asks Jarvis to remember — and forgetting it again.

The store, its encryption and its rules about what reaches the model live in
`jarvis/memory.py`. These skills are the spoken half: four verbs, all private
(see `SkillSpec.private`), so the audit log records that a fact was stored or
read back but never the fact itself.

Forgetting is asymmetric on purpose. One fact is a CONFIRM — the prompt reads
the fact back, because "forget that" matched against a fuzzy store can land on
the wrong one. Everything at once is CRITICAL: it cannot be undone.
"""

from __future__ import annotations

import logging

from ..permissions import Risk
from .registry import SkillContext, SkillResult, fail, ok, skill

log = logging.getLogger(__name__)

#: Facts read back in one reply. The rest are in the HUD's Memory tab.
_SPOKEN_FACTS = 5


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?", "।")) else text + "."


#: Said when nothing can be written (no DPAPI): the fact lasts this session only.
_NOT_SAVED = (" This PC can't store it encrypted, so I'll forget it when Jarvis restarts.",
              " ये PC इसे encrypted सेव नहीं कर सकता, इसलिए Jarvis बंद होने पर भूल जाऊँगा।")


@skill(
    name="remember_fact",
    description=(
        "Remember a fact for later conversations — only when the user explicitly "
        "asks you to remember something. Never store things on your own initiative."
    ),
    risk=Risk.SAFE,
    category="memory",
    params={
        "fact": "The fact as a complete sentence in the user's words, e.g. "
                "\"My sister's name is Sana\"",
        "category": "One word grouping it: person, place, preference, date, or general",
    },
    examples=[
        "remember that my sister's name is sana",
        "remember my wifi password is on the fridge",
        "yaad rakhna ki meri behen ka naam sana hai",
        "yaad rakho ki mera birthday 5 march ko hai",
    ],
    private=True,
)
def remember_fact(fact: str, category: str = "general", ctx: SkillContext = None) -> object:
    from ..memory import memory

    text = (fact or "").strip()
    if not text:
        return fail("What should I remember?", "क्या याद रखूँ?", detail="empty fact")
    try:
        memory.add(text, category, source=ctx.source if ctx else "voice")
    except ValueError:
        return fail("What should I remember?", "क्या याद रखूँ?", detail="empty fact")

    if not memory.persistent:
        return ok("Okay, I'll remember that." + _NOT_SAVED[0],
                  "ठीक है, याद रखूँगा।" + _NOT_SAVED[1],
                  detail="remembered 1 fact (this session only)")
    return ok("Okay, I'll remember that.", "ठीक है, याद रखूँगा।", detail="remembered 1 fact")


@skill(
    name="recall_facts",
    description=(
        "Say what the user has asked you to remember — everything, or only what is "
        "about a topic. Use when they ask what you remember."
    ),
    risk=Risk.SAFE,
    category="memory",
    params={"topic": "What to look for, e.g. \"sana\" or \"birthday\"; empty for everything"},
    examples=[
        "what do you remember", "what do you remember about sana",
        "tumhe kya yaad hai", "what did i ask you to remember",
    ],
    private=True,
)
def recall_facts(topic: str = "", ctx: SkillContext = None) -> object:
    from ..memory import memory

    everything = memory.all()
    if not everything:
        return ok("You haven't asked me to remember anything yet.",
                  "आपने अभी तक मुझे कुछ याद रखने को नहीं कहा है।", detail="no facts")

    wanted = (topic or "").strip()
    facts = memory.find(wanted, limit=len(everything)) if wanted else everything
    if not facts:
        return ok(f"I don't remember anything about {wanted}.",
                  f"{wanted} के बारे में मुझे कुछ याद नहीं।", detail="no match")

    spoken = " ".join(_sentence(f.text) for f in facts[:_SPOKEN_FACTS])
    more = len(facts) - _SPOKEN_FACTS
    tail_en = f" And {more} more in the Memory tab." if more > 0 else ""
    tail_hi = f" और {more} बातें Memory टैब में हैं।" if more > 0 else ""
    return ok(f"You told me: {spoken}{tail_en}", f"आपने बताया था: {spoken}{tail_hi}",
              detail=f"recalled {min(len(facts), _SPOKEN_FACTS)} of {len(facts)}")


def _prepare_forget(args: dict, ctx: SkillContext) -> dict | SkillResult:
    """Find the one fact meant, and read it back in the question."""
    from ..memory import memory

    what = (args.get("what") or "").strip()
    if not what:
        return fail("What should I forget?", "क्या भूल जाऊँ?", detail="empty")
    matches = memory.find(what, limit=1)
    if not matches:
        return fail(f"I don't remember anything about {what}.",
                    f"{what} के बारे में मुझे कुछ याद नहीं।", detail="no match")
    fact = matches[0]
    ctx.prepared["fact_id"] = fact.id
    return dict(args, _prompt_en=f"Forget “{fact.text}”?", _prompt_hi=f"“{fact.text}” भूल जाऊँ?")


@skill(
    name="forget_fact",
    description="Forget one thing the user asked you to remember",
    risk=Risk.CONFIRM,
    category="memory",
    params={"what": "Words from the fact to forget, e.g. \"sister's name\""},
    examples=[
        "forget that my sister's name is sana", "forget my wifi password",
        "bhool jao ki meri behen ka naam sana hai",
    ],
    prepare=_prepare_forget,
    private=True,
)
def forget_fact(what: str, ctx: SkillContext = None) -> object:
    from ..memory import memory

    fact_id = ctx.prepared.get("fact_id") if ctx else None
    if not fact_id:
        # Only reachable without the registry (a direct call): find it now.
        matches = memory.find(what, limit=1)
        fact_id = matches[0].id if matches else None
    if not fact_id or not memory.delete(fact_id):
        return fail("I couldn't find that any more.", "वो अब मिला नहीं।", detail="not found")
    return ok("Forgotten.", "भूल गया।", detail="forgot 1 fact")


def _prepare_forget_all(args: dict, ctx: SkillContext) -> dict | SkillResult:
    from ..memory import memory

    count = len(memory.all())
    if not count:
        return fail("There's nothing to forget.", "भूलने को कुछ है ही नहीं।", detail="no facts")
    ctx.prepared["count"] = count
    noun = "thing" if count == 1 else "things"
    return dict(args, _prompt_en=f"Forget all {count} {noun} you asked me to remember?",
                _prompt_hi=f"आपकी बताई सारी {count} बातें भूल जाऊँ?")


@skill(
    name="forget_all_memory",
    description="Forget everything the user has asked you to remember. Cannot be undone.",
    risk=Risk.CRITICAL,
    category="memory",
    examples=["forget everything", "forget everything you remember", "sab bhool jao"],
    prepare=_prepare_forget_all,
    private=True,
)
def forget_all_memory(ctx: SkillContext = None) -> object:
    from ..memory import memory

    count = memory.clear()
    return ok(f"Done — I've forgotten all {count}.", f"हो गया — सारी {count} बातें भूल गया।",
              detail=f"forgot {count} fact(s)")
