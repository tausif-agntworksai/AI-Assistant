# -*- coding: utf-8 -*-
"""Remembering, recalling and forgetting — said aloud, and seen in the HUD.

The store's own rules (encryption, per-account files, relevance) are in
`test_memory.py`. These are about the spoken half and its promises: the right
words reach the right skill and nothing else; the permission is honoured; the
plain-text audit log never gets a copy of a fact; "forget" deletes exactly what
it read back; and the model sees a fact only with consent and only when the
question touches it.
"""

import sys

import pytest

from jarvis import memory as memory_module
from jarvis.memory import MemoryStore
from jarvis.nlu.rules import route
from jarvis.permissions import Capability, gate
from jarvis.skills import load_all, registry
from jarvis.skills.registry import SkillContext

load_all()


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A private store in a temp folder, with the memory permission granted."""
    from jarvis.permissions import consent

    monkeypatch.setattr(MemoryStore, "_current_account", staticmethod(lambda: "uid-test"))
    made = MemoryStore(directory=tmp_path)
    monkeypatch.setattr(memory_module, "memory", made)
    monkeypatch.setattr(consent, "allows", lambda capability: True)
    return made


@pytest.fixture
def audited(monkeypatch):
    """Every audit line written, as the dicts `audit()` was called with."""
    rows: list[dict] = []
    module = sys.modules["jarvis.skills.registry"]
    monkeypatch.setattr(module, "audit",
                        lambda action, **fields: rows.append({"action": action, **fields}))
    return rows


@pytest.fixture
def confirm(monkeypatch):
    """Answers every confirmation with `answer["yes"]`, recording the prompts."""
    asked: list[str] = []
    answer = {"yes": True}
    previous = gate._confirmer
    gate.set_confirmer(lambda en, hi, risk: (asked.append(en), answer["yes"])[1])
    yield asked, answer
    gate.set_confirmer(previous)


def _say(text, **ctx):
    intent = route(text, threshold=70.0)
    assert intent is not None, f"{text!r} routed nowhere"
    return registry.execute(intent.skill, intent.args,
                            SkillContext(transcript=text, **ctx))


# --- the words -----------------------------------------------------------------


@pytest.mark.parametrize("said, skill, args", [
    ("remember that my sister's name is Sana", "remember_fact",
     {"fact": "my sister's name is Sana"}),
    ("hey jarvis, remember my wifi password is on the fridge.", "remember_fact",
     {"fact": "my wifi password is on the fridge"}),
    ("yaad rakhna ki meri behen ka naam Sana hai", "remember_fact",
     {"fact": "meri behen ka naam Sana hai"}),
    ("याद रखना कि मेरी बहन का नाम सना है।", "remember_fact",
     {"fact": "मेरी बहन का नाम सना है"}),
    ("what do you remember", "recall_facts", {}),
    ("what do you remember about sana", "recall_facts", {"topic": "sana"}),
    ("do you remember sana", "recall_facts", {"topic": "sana"}),
    ("tumhe kya yaad hai", "recall_facts", {}),
    ("तुम्हें क्या याद है", "recall_facts", {}),
    ("forget that my sister's name is sana", "forget_fact",
     {"what": "my sisters name is sana"}),
    ("bhool jao ki meri behen ka naam sana hai", "forget_fact",
     {"what": "meri behen ka naam sana hai"}),
    ("forget everything", "forget_all_memory", {}),
    ("sab bhool jao", "forget_all_memory", {}),
    ("सब भूल जाओ", "forget_all_memory", {}),
])
def test_memory_phrases_reach_the_memory_skills(said, skill, args):
    intent = route(said, threshold=70.0)
    assert (intent.skill, intent.args) == (skill, args)


@pytest.mark.parametrize("said, skill", [
    ("remind me to call mom", "add_reminder"),       # a reminder, not a fact
    ("yaad dila do ki dawai leni hai", "add_reminder"),
    ("note that the meeting is at 5", "add_note"),
    ("forget it", "never_mind"),                       # "never mind", not a deletion
    ("forget that", "never_mind"),
])
def test_neighbouring_commands_keep_their_meaning(said, skill):
    assert route(said, threshold=70.0).skill == skill


def test_remember_to_is_left_for_the_model():
    """"Remember to call mom" is a reminder in disguise; storing it as a fact
    would make it a thing Jarvis knows instead of a thing it says at 5 pm."""
    intent = route("remember to call mom", threshold=70.0)
    assert intent is None or intent.skill != "remember_fact"


# --- remembering and reading back --------------------------------------------------


def test_remember_then_recall(store):
    assert _say("remember that my sister's name is Sana").ok
    reply = _say("what do you remember about sana").text("en")
    assert "my sister's name is Sana." in reply


def test_recall_with_nothing_stored_says_so(store):
    assert "haven't asked me" in _say("what do you remember").text("en")


def test_without_the_permission_nothing_is_stored(store, monkeypatch):
    from jarvis.permissions import consent

    monkeypatch.setattr(consent, "allows", lambda capability: capability is not Capability.MEMORY)
    result = _say("remember that my sister's name is Sana")
    assert not result.ok and "permission" in result.text("en")
    assert store.all() == []


def test_a_fact_never_reaches_the_plain_text_audit_log(store, audited):
    _say("remember that my locker code is 4321")
    _say("what do you remember about my locker")
    assert audited, "nothing was audited at all"
    written = repr(audited)
    assert "4321" not in written and "locker" not in written
    assert audited[0]["action"] == "remember_fact"
    assert audited[0]["args"] == {"fact": "(private)", "category": "(private)"} \
        or audited[0]["args"] == {"fact": "(private)"}
    assert audited[0]["transcript"] == ""


def test_an_ordinary_skill_is_still_audited_in_full(audited):
    registry.execute("get_time", {}, SkillContext(transcript="what time is it"))
    assert audited[-1]["transcript"] == "what time is it"


# --- forgetting ---------------------------------------------------------------------


def test_forget_reads_the_fact_back_and_deletes_exactly_that_one(store, confirm):
    asked, _ = confirm
    store.add("My sister's name is Sana")
    store.add("Sana's birthday is in May")
    result = _say("forget that my sister's name is sana")
    assert result.ok
    assert asked == ["Forget “My sister's name is Sana”?"]
    assert [f.text for f in store.all()] == ["Sana's birthday is in May"]


def test_saying_no_keeps_the_fact(store, confirm):
    _, answer = confirm
    answer["yes"] = False
    store.add("My sister's name is Sana")
    assert not _say("forget that my sister's name is sana").ok
    assert len(store.all()) == 1


def test_forgetting_something_never_stored_asks_nothing(store, confirm):
    asked, _ = confirm
    result = _say("forget that my car is blue")
    assert not result.ok and asked == []


def test_forget_everything_asks_with_the_count_then_clears(store, confirm):
    asked, _ = confirm
    store.add("My sister's name is Sana")
    store.add("My locker code is on a sticker")
    assert _say("forget everything").ok
    assert asked == ["Forget all 2 things you asked me to remember?"]
    assert store.all() == []


def test_forget_everything_with_nothing_stored_asks_nothing(store, confirm):
    asked, _ = confirm
    assert not _say("forget everything").ok
    assert asked == []


def test_what_one_skill_prepared_never_reaches_the_next(store, confirm):
    """One turn, one context, several skills: `prepared` is emptied each time."""
    store.add("My sister's name is Sana")
    ctx = SkillContext(transcript="forget sana")
    registry.execute("forget_fact", {"what": "sana"}, ctx)
    registry.execute("get_time", {}, ctx)
    assert ctx.prepared == {}


# --- what the model is told -------------------------------------------------------------


def test_the_model_sees_only_facts_the_question_touches(store):
    from jarvis.orchestrator import orchestrator

    store.add("My sister's name is Sana")
    store.add("My car is a blue Swift")
    context = orchestrator._live_context("what should I get my sister for her birthday")
    assert context["facts"] == ["My sister's name is Sana"]
    assert "facts" not in orchestrator._live_context("what's the weather like")


def test_without_the_permission_the_model_sees_no_facts(store, monkeypatch):
    from jarvis.orchestrator import orchestrator
    from jarvis.permissions import consent

    store.add("My sister's name is Sana")
    monkeypatch.setattr(consent, "allows", lambda capability: capability is not Capability.MEMORY)
    assert "facts" not in orchestrator._live_context("what is my sister's name")


def test_facts_are_their_own_line_in_the_prompt():
    from jarvis.nlu.llm import Brain

    note = Brain._context_note({"time": "5 PM", "facts": ["My sister's name is Sana, 12"]})
    assert note == ("[context: time is 5 PM]\n"
                    "[the user asked you to remember: My sister's name is Sana, 12]\n")


# --- the HUD's Memory tab -----------------------------------------------------------------


@pytest.fixture
def api(store):
    from fastapi.testclient import TestClient

    from jarvis.security import API_TOKEN, session
    from jarvis.server import create_app

    class _Engine:
        def pause(self):
            pass

    session.unlock("tester@example.com", "uid-1", ttl_sec=600)
    with TestClient(create_app(_Engine()),
                    headers={"Authorization": f"Bearer {API_TOKEN}"}) as client:
        yield client
    session.lock("test teardown")


def test_the_memory_tab_lists_deletes_and_clears(api, store):
    kept = store.add("My sister's name is Sana")
    store.add("My car is a blue Swift")
    listed = api.get("/memory").json()
    assert {f["text"] for f in listed["facts"]} == {"My sister's name is Sana",
                                                     "My car is a blue Swift"}
    assert api.post("/memory/delete", json={"id": kept.id}).json() == {"ok": True}
    assert api.post("/memory/delete", json={"id": kept.id}).status_code == 404
    assert api.post("/memory/clear").json() == {"cleared": 1}
    assert api.get("/memory").json()["facts"] == []


def test_the_memory_tab_is_shut_while_signed_out(api, store, monkeypatch):
    """Launched by the desktop app, an unlocked session is what opens the door."""
    from jarvis.security import session

    monkeypatch.setenv("JARVIS_REQUIRE_SESSION", "1")
    store.add("My sister's name is Sana")
    session.lock("test")
    assert api.get("/memory").status_code == 423
    assert api.post("/memory/clear").status_code == 423
    assert len(store.all()) == 1


def test_signing_out_drops_the_decrypted_facts(api, store):
    store.add("My sister's name is Sana")
    assert store._facts
    api.post("/session/lock")
    assert store._facts is None
