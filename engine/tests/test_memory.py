# -*- coding: utf-8 -*-
"""Long-term memory: kept encrypted, per account, and shared with the model
only when the question touches it."""

import pytest

from jarvis import memory as memory_module
from jarvis.memory import MemoryStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    account = {"uid": "uid-alice"}
    monkeypatch.setattr(MemoryStore, "_current_account", staticmethod(lambda: account["uid"]))
    made = MemoryStore(directory=tmp_path)
    made.account = account  # let a test switch who is signed in
    return made


def test_a_fact_survives_a_restart_and_is_not_on_disk_in_plain_text(store, tmp_path):
    pytest.importorskip("win32crypt")
    store.add("My sister's name is Sana")
    again = MemoryStore(directory=tmp_path)
    assert [f.text for f in again.all()] == ["My sister's name is Sana"]
    blob = next(tmp_path.glob("memory-*.bin")).read_bytes()
    assert b"Sana" not in blob and "Sana".encode("utf-16-le") not in blob


def test_one_account_never_sees_anothers_facts(store):
    store.add("My sister's name is Sana")
    store.account["uid"] = "uid-bob"
    assert store.all() == []
    store.account["uid"] = "uid-alice"
    assert len(store.all()) == 1


def test_without_encryption_nothing_is_written(store, tmp_path, monkeypatch):
    """A plaintext memory file is worse than one that lasts until restart."""
    monkeypatch.setattr(memory_module, "_protect", lambda data: None)
    store.add("My sister's name is Sana")
    assert store.persistent is False
    assert [f.text for f in store.all()] == ["My sister's name is Sana"]
    assert list(tmp_path.glob("memory-*")) == []


def test_the_same_fact_twice_is_kept_once(store):
    first = store.add("My sister's name is Sana")
    second = store.add("my sister's name is  sana")
    assert first.id == second.id and len(store.all()) == 1


def test_the_oldest_facts_go_past_the_cap(store, monkeypatch):
    monkeypatch.setattr(memory_module, "MAX_FACTS", 3)
    for n in range(5):
        store.add(f"fact number {n} about the garden")
    assert sorted(f.text for f in store.all()) == [
        "fact number 2 about the garden", "fact number 3 about the garden",
        "fact number 4 about the garden"]


def test_an_empty_fact_is_refused(store):
    with pytest.raises(ValueError):
        store.add("   ")


@pytest.mark.parametrize("asked", [
    "what is my sister's name",
    "meri sister ka naam kya hai",
])
def test_a_question_finds_the_fact_it_is_about(store, asked):
    store.add("My sister's name is Sana")
    store.add("My office is in Bandra")
    found = store.relevant(asked)
    assert [f.text for f in found] == ["My sister's name is Sana"]


def test_romanised_hindi_finds_a_hindi_fact(store):
    store.add("meri behen ka naam Sana hai")
    assert store.relevant("meri bahen ka naam kya hai")


def test_an_unrelated_question_carries_no_personal_facts(store):
    """The model is a third party; the weather needs nothing about the family."""
    store.add("My sister's name is Sana")
    store.add("My office is in Bandra")
    assert store.relevant("what's the weather like today") == []


def test_what_reaches_the_model_is_capped(store, monkeypatch):
    for n in range(12):
        store.add(f"the garden fact number {n} " + "x" * 120)
    picked = store.relevant("tell me about the garden")
    assert len(picked) <= memory_module.CONTEXT_FACTS
    assert sum(len(f.text) for f in picked) <= memory_module.CONTEXT_CHARS


def test_facts_can_be_deleted_one_by_one_or_all_at_once(store):
    keep = store.add("My office is in Bandra")
    gone = store.add("My sister's name is Sana")
    assert store.delete(gone.id) is True
    assert store.delete(gone.id) is False
    assert [f.id for f in store.all()] == [keep.id]
    assert store.clear() == 1 and store.all() == []


def test_signing_out_drops_what_was_loaded(store):
    store.add("My sister's name is Sana")
    store.drop_cache()
    assert store._facts is None
