"""When the fast transcript is good enough on its own.

The tiered recogniser escalates on decoder confidence, and on real speech that
signal says nothing: across 212 logged utterances that ran both passes, the fast
model averaged 0.29 and the accurate one 0.31, both far under the 0.62
threshold — so nearly every utterance paid for the slow model, five to nine
seconds each.

What the same log does show is *when the slow pass changes nothing*. Wherever
the fast pass hit a regex rule for a skill that takes only closed parameters —
none at all, a number, a yes/no, a fixed list — the accurate pass never chose a
different skill or a different argument. It only ever changed open text (an
app name, a message, a search) or failed to route. So those commands, and an
app name the index resolves without doubt, skip it. Everything else is decided
exactly as before.
"""

from __future__ import annotations

import enum
import types
import typing
from typing import Any

#: Skills whose one open argument names an installed application. A certain
#: match in the app index settles what was meant as well as the slow model.
APP_ARGUMENT_SKILLS: dict[str, str] = {
    "open_app": "app",
    "close_app": "app",
    "switch_to_app": "app",
}


def closed_parameters(spec: Any) -> bool:
    """True when every argument the skill takes comes from a closed set.

    No parameters, numbers, booleans, `Literal` choices and enums are closed: a
    mishearing that still matched the rule cannot have changed them into
    something else plausible. Any `str` is open — it is where the two passes
    were seen to disagree.
    """
    for name in spec.signature.parameters:
        if name in ("ctx", "self"):
            continue
        hint = spec.hints.get(name, str)
        if typing.get_origin(hint) in (typing.Union, types.UnionType):
            hint = next((a for a in typing.get_args(hint) if a is not type(None)), str)
        if typing.get_origin(hint) is typing.Literal:
            continue
        if hint in (int, float, bool):
            continue
        if isinstance(hint, type) and issubclass(hint, enum.Enum):
            continue
        return False
    return True


def fast_pass_is_enough(intent: Any) -> bool:
    """Whether a fast-pass transcript that routed to `intent` needs no second pass."""
    if intent is None or getattr(intent, "matched_by", "") != "rule":
        return False

    from ..skills.registry import registry

    spec = registry.get(intent.skill)
    if spec is None:
        return False
    if closed_parameters(spec):
        return True
    argument = APP_ARGUMENT_SKILLS.get(intent.skill)
    if argument:
        return app_is_certain(str(intent.args.get(argument) or ""))
    return False


def app_is_certain(name: str) -> bool:
    """A name the app index resolves confidently and without a rival."""
    if not name.strip():
        return False
    try:
        from ..app_index import CONFIDENT, app_index

        hits = app_index.search(name, limit=2)
        return bool(hits) and hits[0][1] >= CONFIDENT and not app_index.ambiguous(name)
    except Exception:  # noqa: BLE001 - when in doubt, take the second opinion
        return False
