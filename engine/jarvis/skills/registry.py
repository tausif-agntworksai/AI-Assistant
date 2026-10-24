"""The skill registry.

One decorator is the single source of truth for three consumers that would
otherwise drift apart:

  1. the offline rule matcher (via `examples` and `name`)
  2. Claude's tool schema (via type hints and `params`)
  3. the permission gate (via `risk`)

Adding a capability means writing one function. Nothing else needs updating.
"""

from __future__ import annotations

import enum
import inspect
import logging
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, get_args, get_origin

from .. import net
from ..cancel import Cancelled
from ..permissions import (
    Capability,
    PermissionDenied,
    Risk,
    audit,
    capability_for,
    gate,
)

log = logging.getLogger(__name__)


# --- results ---------------------------------------------------------------


@dataclass
class Reply:
    """A spoken response in both languages.

    Skills provide both so the assistant can answer in whichever language it
    was addressed in without a translation round-trip.
    """

    en: str
    hi: str = ""

    def text(self, language: str = "en") -> str:
        if (language or "").lower().startswith("hi") and self.hi:
            return self.hi
        return self.en

    def __str__(self) -> str:
        return self.en


@dataclass
class SkillResult:
    ok: bool
    reply: Reply
    data: dict[str, Any] = field(default_factory=dict)
    detail: str = ""

    def text(self, language: str = "en") -> str:
        return self.reply.text(language)


def ok(en: str, hi: str = "", detail: str = "", **data: Any) -> SkillResult:
    return SkillResult(True, Reply(en, hi), data, detail)


def fail(en: str, hi: str = "", detail: str = "", **data: Any) -> SkillResult:
    return SkillResult(False, Reply(en, hi), data, detail)


@dataclass
class SkillContext:
    """Ambient information a skill may need. Injected, never part of the schema."""

    language: str = "en"
    transcript: str = ""
    source: str = "voice"  # voice | text | hud
    dry_run: bool = False
    #: Email of the signed-in account, recorded in the audit log so a shared
    #: machine's history says who asked for what.
    account: str = ""
    #: What the assistant most recently resolved, by kind — {"contact":
    #: "Sana Ahmed", "app": "Google Chrome"}. A skill that needs to know who
    #: "her" was can ask instead of re-deriving it from the transcript.
    recent: dict[str, str] = field(default_factory=dict)
    #: What this skill's `prepare` step resolved and the user then confirmed —
    #: the exact window named in "Send a picture of “Inbox” …?", the exact
    #: fact in "Forget “…”?". Handed over here rather than as an argument, so
    #: it is not something the model can pass, and the skill acts on what was
    #: confirmed rather than on a fresh lookup that may since have changed.
    #: Emptied at the start of every `execute`.
    prepared: dict[str, Any] = field(default_factory=dict)


# --- specification ---------------------------------------------------------


@dataclass
class SkillSpec:
    name: str
    func: Callable[..., SkillResult]
    description: str
    risk: Risk = Risk.SAFE
    params: dict[str, str] = field(default_factory=dict)
    examples: list[str] = field(default_factory=list)
    category: str = "general"
    confirm_en: str = ""
    confirm_hi: str = ""
    hidden: bool = False  # kept out of Claude's tool list
    #: True when this skill cannot do anything useful without a connection.
    #: Checked before the skill runs, so losing the internet produces "weather
    #: needs the internet" instead of the generic "that didn't work" — which is
    #: indistinguishable from a bug and invites the user to try again.
    needs_network: bool = False
    #: Short name for the feature, used in that message. Falls back to the
    #: skill's own name, which reads badly ("get_weather needs the internet").
    network_label: str = ""
    network_label_hi: str = ""
    #: Runs before the confirmation prompt: resolves what the user meant so
    #: the prompt can name it ("Send “hi” to Sana Ahmed on WhatsApp?"), or
    #: returns a `SkillResult` to refuse without asking anything at all. It
    #: must not act — it may only look things up. Keys it adds that start with
    #: "_" feed the prompt only and never reach the skill or the audit log.
    prepare: Callable[[dict[str, Any], SkillContext], dict[str, Any] | SkillResult] | None = None
    #: The arguments are personal (a fact the user asked to be remembered).
    #: The audit log — plain text, shown in the Activity tab — then records
    #: that the skill ran and which arguments it had, never their values, the
    #: words spoken or the reply. Otherwise the encrypted store would have a
    #: readable copy of everything in it sitting next door.
    private: bool = False

    def __post_init__(self) -> None:
        self.signature = inspect.signature(self.func)
        try:
            self.hints = typing.get_type_hints(self.func)
        except Exception:  # noqa: BLE001 - forward refs we can't resolve
            self.hints = {}
        self.wants_context = any(
            p.annotation is SkillContext or name == "ctx"
            for name, p in self.signature.parameters.items()
        )
        self.capability = capability_for(self.name, self.category)

    def offline_prompts(self) -> tuple[str, str]:
        label = self.network_label or self.description
        return net.offline_message(label, self.network_label_hi or label)

    def confirm_prompts(self, args: dict[str, Any]) -> tuple[str, str]:
        """Build the confirmation question, interpolating the arguments.

        A `prepare` step that knows the declared template would be untrue —
        "Send it?" when what will actually happen is opening a search — sets
        `_prompt_en`/`_prompt_hi` to say what will really happen instead.
        """
        if args.get("_prompt_en"):
            en = str(args["_prompt_en"])
            return en, str(args.get("_prompt_hi") or en)

        default_en = f"{self.description}. Confirm?"
        default_hi = f"{self.description}. Confirm karein?"
        try:
            en = (self.confirm_en or default_en).format(**args)
            hi = (self.confirm_hi or default_hi).format(**args)
        except (KeyError, IndexError):
            en, hi = default_en, default_hi
        return en, hi

    def json_schema(self) -> dict[str, Any]:
        """Anthropic tool schema, derived from the function signature."""
        properties: dict[str, Any] = {}
        required: list[str] = []

        for pname, param in self.signature.parameters.items():
            if pname in ("ctx", "self") or param.annotation is SkillContext:
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue

            schema = _type_to_schema(self.hints.get(pname, str))
            if pname in self.params:
                schema["description"] = self.params[pname]
            if param.default is not inspect.Parameter.empty and param.default is not None:
                schema["default"] = param.default
            properties[pname] = schema

            if param.default is inspect.Parameter.empty:
                required.append(pname)

        description = self.description
        if self.examples:
            description += "\nExample phrasings: " + "; ".join(f'"{e}"' for e in self.examples[:6])

        return {
            "name": self.name,
            "description": description,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }


def _type_to_schema(annotation: Any) -> dict[str, Any]:
    """Map a Python type hint onto a JSON Schema fragment."""
    origin = get_origin(annotation)

    if origin is Literal:
        values = list(get_args(annotation))
        kind = "number" if values and isinstance(values[0], (int, float)) else "string"
        return {"type": kind, "enum": values}

    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        # Optional[X] -> schema for X; the gate treats missing as absent anyway.
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        return _type_to_schema(non_none[0]) if non_none else {"type": "string"}

    if origin in (list, tuple):
        args = get_args(annotation)
        return {"type": "array", "items": _type_to_schema(args[0]) if args else {"type": "string"}}

    if origin is dict:
        return {"type": "object"}

    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return {"type": "string", "enum": [m.value for m in annotation]}

    return {
        bool: {"type": "boolean"},
        int: {"type": "integer"},
        float: {"type": "number"},
        str: {"type": "string"},
    }.get(annotation, {"type": "string"})


# --- registry --------------------------------------------------------------


def _public(args: dict[str, Any]) -> dict[str, Any]:
    """The arguments a skill receives and the audit log records.

    Drops the prompt-only keys a `prepare` step adds (they start with "_") and
    the injected context, which is not an argument anyone passed.
    """
    return {k: v for k, v in args.items() if not k.startswith("_") and k != "ctx"}


def _audit(spec: SkillSpec, ctx: SkillContext, args: dict[str, Any], *,
           reply: str = "", **fields: Any) -> None:
    """One audit line for `spec`, honouring `private`.

    `reply` is what the skill said, recorded as the detail when nothing more
    specific was given — unless the skill is private, when it may be the very
    thing that must not be written down ("you told me your PIN is…").
    """
    detail = fields.pop("detail", "") or ("" if spec.private else reply)
    if spec.private:
        args = {key: "(private)" for key in args}
    audit(spec.name, risk=spec.risk.value, args=args, detail=detail, source=ctx.source,
          transcript="" if spec.private else ctx.transcript, account=ctx.account, **fields)


class SkillRegistry:
    def __init__(self) -> None:
        self._skills: dict[str, SkillSpec] = {}

    def add(self, spec: SkillSpec) -> None:
        if spec.name in self._skills:
            log.warning("Skill %r redefined", spec.name)
        self._skills[spec.name] = spec

    def get(self, name: str) -> SkillSpec | None:
        return self._skills.get(name)

    def all(self) -> list[SkillSpec]:
        return list(self._skills.values())

    def by_category(self) -> dict[str, list[SkillSpec]]:
        out: dict[str, list[SkillSpec]] = {}
        for spec in self._skills.values():
            out.setdefault(spec.category, []).append(spec)
        return out

    def names(self) -> list[str]:
        return sorted(self._skills)

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [s.json_schema() for s in self._skills.values() if not s.hidden]

    def execute(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        ctx: SkillContext | None = None,
    ) -> SkillResult:
        """Run a skill. The one place permissions are enforced and actions logged."""
        args = dict(args or {})
        ctx = ctx or SkillContext()
        # One turn can run several skills with the same context; what one
        # skill's `prepare` resolved must never reach the next.
        ctx.prepared = {}
        spec = self._skills.get(name)

        if spec is None:
            audit(name, allowed=False, ok=False, detail="unknown skill",
                  source=ctx.source, transcript=ctx.transcript, account=ctx.account)
            return fail(f"I don't know how to {name.replace('_', ' ')}.",
                        f"Mujhe {name.replace('_', ' ')} karna nahi aata.")

        args = self._coerce_args(spec, args)

        # Consent before confirmation: a capability the user switched off is
        # not something to ask about, it's something we can't do.
        if not gate.check_consent(spec.capability):
            return self._refuse_capability(spec, args, ctx)

        # Before the confirmation prompt, for the same reason consent is: there
        # is no point asking "shall I look up the weather?" when the answer
        # cannot be reached either way.
        if spec.needs_network and not ctx.dry_run and not net.is_online():
            return self._refuse_offline(spec, args, ctx)

        # Resolve before asking, so the question names what will actually
        # happen — and so a request that cannot succeed is refused before the
        # user has sat through a spoken confirmation for it.
        if spec.prepare is not None:
            try:
                prepared = spec.prepare(dict(args), ctx)
            except Exception as exc:  # noqa: BLE001 - a lookup must not kill the engine
                log.exception("Preparing %s failed", spec.name)
                prepared = fail("That didn't work.", "Ye kaam nahi ho paya.",
                                detail=f"prepare: {type(exc).__name__}: {exc}")
            if isinstance(prepared, SkillResult):
                _audit(spec, ctx, _public(args), allowed=True, ok=prepared.ok,
                       detail="before confirmation: " + (
                           prepared.detail or ("" if spec.private else prepared.reply.en)))
                return prepared
            args = prepared

        public = _public(args)

        if ctx.dry_run:
            detail = f"{spec.name}({', '.join(f'{k}={v!r}' for k, v in public.items())})"
            log.info("DRY RUN: %s [risk=%s]", detail, spec.risk.value)
            _audit(spec, ctx, public, allowed=True, ok=True,
                   detail="dry-run: " + (spec.name if spec.private else detail))
            return ok(f"Dry run: would {detail}", detail=detail)

        prompt_en, prompt_hi = spec.confirm_prompts(args)
        if not gate.check(spec.name, spec.risk, prompt_en, prompt_hi, ctx.language):
            _audit(spec, ctx, public, allowed=False, ok=False, detail="denied at confirmation")
            return fail("Cancelled.", "Theek hai, rehne dete hain.")

        call_args = dict(public)
        if spec.wants_context:
            call_args["ctx"] = ctx

        try:
            result = spec.func(**call_args)
        except Cancelled:
            # Not a failure of the skill: the turn was called off at one of its
            # checkpoints. The orchestrator turns this into a quiet ending.
            _audit(spec, ctx, public, allowed=True, ok=False, detail="cancelled")
            raise
        except PermissionDenied as exc:
            _audit(spec, ctx, public, allowed=False, ok=False, detail=str(exc))
            return fail("I'm not allowed to do that.", "Mujhe iski ijazat nahi hai.")
        except TypeError as exc:
            log.error("Bad arguments for %s: %s", spec.name, exc)
            _audit(spec, ctx, public, allowed=True, ok=False, detail=f"TypeError: {exc}")
            return fail("I didn't catch what to apply that to.",
                        "Samajh nahi aaya kis cheez pe karna hai.")
        except Exception as exc:  # noqa: BLE001 - one bad skill must not kill the engine
            log.exception("Skill %s failed", spec.name)
            _audit(spec, ctx, public, allowed=True, ok=False,
                   detail=f"{type(exc).__name__}: {exc}")
            return fail("That didn't work.", "Ye kaam nahi ho paya.")

        if not isinstance(result, SkillResult):
            result = ok(str(result))

        _audit(spec, ctx, public, allowed=True, ok=result.ok, detail=result.detail,
               reply=result.reply.en)
        return result

    @staticmethod
    def _refuse_capability(
        spec: SkillSpec, args: dict[str, Any], ctx: SkillContext
    ) -> SkillResult:
        """Explain which permission is missing, and where to turn it back on."""
        capability: Capability = spec.capability  # type: ignore[assignment]
        log.info("Blocked %s — %s consent not granted", spec.name, capability.value)
        _audit(spec, ctx, args, allowed=False, ok=False,
               detail=f"capability not granted: {capability.value}")
        return fail(
            f"I don't have permission to use {capability.label}. "
            f"You can turn it on under Permissions.",
            f"मुझे {capability.label_hi} की इजाज़त नहीं है। "
            f"Permissions में जाकर इसे चालू कर सकते हैं।",
            detail=f"capability:{capability.value}",
        )

    @staticmethod
    def _refuse_offline(
        spec: SkillSpec, args: dict[str, Any], ctx: SkillContext
    ) -> SkillResult:
        """Say the feature needs a connection, and that the rest still works.

        Recorded in the audit log as a refusal rather than a failure, because it
        is one: nothing was attempted. A run of these in the log is a connection
        problem, which is worth being able to see at a glance.
        """
        log.info("Blocked %s — no connectivity", spec.name)
        _audit(spec, ctx, args, allowed=False, ok=False,
               detail="offline: feature needs the internet")
        message_en, message_hi = spec.offline_prompts()
        return fail(message_en, message_hi, detail="offline")

    @staticmethod
    def _coerce_args(spec: SkillSpec, args: dict[str, Any]) -> dict[str, Any]:
        """Coerce values to their annotated types.

        Speech recognition and LLMs both hand back strings for everything, so
        `set_volume(level="50")` needs to reach an `int` parameter as 50.
        """
        out: dict[str, Any] = {}
        for key, value in args.items():
            if key not in spec.signature.parameters:
                continue  # silently drop hallucinated arguments
            target = spec.hints.get(key)
            try:
                if target is int and not isinstance(value, bool):
                    out[key] = int(float(value))
                elif target is float:
                    out[key] = float(value)
                elif target is bool and isinstance(value, str):
                    out[key] = value.strip().lower() in ("true", "yes", "1", "on", "haan", "ha")
                else:
                    out[key] = value
            except (TypeError, ValueError):
                out[key] = value
        return out


registry = SkillRegistry()


def skill(
    name: str,
    description: str,
    risk: Risk = Risk.SAFE,
    params: dict[str, str] | None = None,
    examples: list[str] | None = None,
    category: str = "general",
    confirm_en: str = "",
    confirm_hi: str = "",
    hidden: bool = False,
    needs_network: bool = False,
    network_label: str = "",
    network_label_hi: str = "",
    prepare: Callable[[dict[str, Any], SkillContext], dict[str, Any] | SkillResult] | None = None,
    private: bool = False,
) -> Callable[[Callable[..., SkillResult]], Callable[..., SkillResult]]:
    """Register a function as a skill. See the module docstring."""

    def decorator(func: Callable[..., SkillResult]) -> Callable[..., SkillResult]:
        registry.add(
            SkillSpec(
                name=name,
                func=func,
                description=description,
                risk=risk,
                params=params or {},
                examples=examples or [],
                category=category,
                confirm_en=confirm_en,
                confirm_hi=confirm_hi,
                hidden=hidden,
                needs_network=needs_network,
                network_label=network_label,
                network_label_hi=network_label_hi,
                prepare=prepare,
                private=private,
            )
        )
        return func

    return decorator
