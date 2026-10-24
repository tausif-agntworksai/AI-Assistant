# -*- coding: utf-8 -*-
"""The installed app must contain every skill the source tree has.

PyInstaller only bundles what it can see imported, and skill modules are
imported by name at runtime. A hand-kept list in the spec once left out
`camera` and `calls`, so the installed app was missing five skills while every
test here passed — nothing in the suite runs the frozen build. These tests keep
the three lists that have to agree as one: the files on disk, `_MODULES`, and
what the spec collects.
"""

from pathlib import Path

from jarvis.skills import _MODULES, failed, load_all

ENGINE = Path(__file__).resolve().parent.parent
SKILLS = ENGINE / "jarvis" / "skills"


def test_every_skill_file_is_loaded():
    on_disk = {path.stem for path in SKILLS.glob("*.py")} - {"__init__", "registry"}
    assert set(_MODULES) == on_disk, (
        f"not loaded: {sorted(on_disk - set(_MODULES))}; "
        f"listed but missing: {sorted(set(_MODULES) - on_disk)}"
    )


def test_the_spec_collects_skill_modules_from_the_directory():
    """A hand list is exactly what went stale; the spec must glob instead."""
    spec = (ENGINE / "jarvis-engine.spec").read_text(encoding="utf-8")
    assert 'jarvis.skills.{path.stem}' in spec
    assert 'glob("*.py")' in spec


def test_no_skill_module_fails_to_import():
    """`--doctor` fails the frozen build on these; the source tree must be clean."""
    load_all(force=True)
    assert not failed, f"skill modules failed to import: {failed}"
