"""The shape every language-model provider has to fit.

Jarvis ships with no API key. That is deliberate — the installer is meant to be
handed to strangers, and a key baked into it would be both extractable and
billed to whoever built it. So the ~50 commands the offline rules recognise work
immediately, and conversation, questions and translation ask for a key the user
supplies.

Six providers, one interface. The interesting design constraint is that this is
a *voice* assistant, which makes model choice a latency decision as much as a
quality one: Groq answers in a couple of hundred milliseconds and Opus takes
several seconds, and for "chrome kholo" the difference between those is the
difference between a product and a demo. So the user picks a model, not just a
provider, and every model carries a speed hint.

Deliberately thin on dependencies. Only Anthropic gets an SDK, because its
tool-use-plus-thinking handling is genuinely intricate; everything else speaks
plain HTTP through `requests`, which the engine already depends on. Three more
SDKs would each land in the PyInstaller bundle, and the installer is already
212 MB.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

log = logging.getLogger(__name__)

REQUEST_TIMEOUT = 60
VALIDATE_TIMEOUT = 20

#: Longest key we will even look at. Nothing legitimate is close to this, and
#: it bounds what an accidental paste can send.
MAX_KEY_CHARS = 512


#: What went wrong, coarsely. Callers branch on this instead of re-reading the
#: message, because "is this the key's fault or the model's?" decides whether to
#: give up or to try a different model — and deciding that by grepping a
#: provider's prose is how you end up telling someone their key is broken when
#: it never was.
ErrorKind = Literal["key", "model", "quota", "network", "provider", "other"]


class LlmError(Exception):
    """Anything that went wrong talking to a provider.

    `friendly` is safe to speak out loud or show in the UI; `str(exc)` may
    contain provider detail worth logging but not worth reading aloud.
    """

    def __init__(self, detail: str, friendly: str, kind: ErrorKind = "other") -> None:
        super().__init__(detail)
        self.friendly = friendly
        self.kind = kind


class Speed(str):
    """How quick a model feels, as a label the settings screen can show."""

    FAST = "fastest"
    BALANCED = "balanced"
    DEEP = "most capable"


@dataclass(frozen=True)
class ModelInfo:
    id: str
    label: str
    #: One of Speed's values, or "" when we have no opinion about this model.
    speed: str = ""
    #: False for models that can't be given tools, which rules them out for
    #: anything except plain question answering.
    supports_tools: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "speed": self.speed,
            "supports_tools": self.supports_tools,
        }


@dataclass
class ToolCall:
    skill: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class Completion:
    """What one turn produced, whichever provider produced it."""

    tool_calls: list[ToolCall] = field(default_factory=list)
    text: str = ""
    refused: bool = False


def image_block(data: bytes, media_type: str) -> dict[str, Any]:
    """A picture inside a message, in the one shape every adapter translates from.

    Anthropic's own shape, for the same reason the tool schemas are: one form
    at the centre, each adapter converting on the way out (OpenAI wants a data
    URL, Gemini `inline_data`). Message content is then a list of these and
    `{"type": "text", "text": ...}` blocks instead of a string.
    """
    import base64

    return {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                        "data": base64.b64encode(data).decode("ascii")}}


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    help_url: str
    default_model: str
    #: Reads a key and either returns or raises LlmError. One live call, because
    #: the provider is the only authority on whether a key works — guessing from
    #: an `sk-` prefix tells you nothing about whether it has been revoked.
    validate_key: Callable[[str], None]
    #: The provider's own model list, filtered to things worth offering.
    list_models: Callable[[str], list[ModelInfo]]
    #: One turn: system prompt, messages, Anthropic-shaped tool schemas.
    complete: Callable[..., Completion]
    #: Models we know about even before a key is entered, so the settings
    #: screen has something to show while the list loads (or if it fails).
    known_models: tuple[ModelInfo, ...] = ()
    #: The same turn, streamed: `complete`'s arguments plus `on_event` (a
    #: callback receiving `streaming.StreamEvent`s as text arrives or a tool
    #: call begins) and `cancel` (a `CancelToken` that closes the connection).
    #: Returns the same `Completion`. None for a provider that can't stream.
    stream: Callable[..., Completion] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "help_url": self.help_url,
            "default_model": self.default_model,
            "known_models": [m.as_dict() for m in self.known_models],
        }


# --- error mapping ---------------------------------------------------------

# Providers quote the key that was rejected inside the very message saying it
# was rejected, and these messages reach the HUD and the log file people attach
# to bug reports. Everything user-facing goes through jarvis.security.redact.
_KEY_REJECTED = "That API key was rejected — check you copied all of it."
_RATE_LIMITED = "That key works, but the account is rate-limited right now."
_NO_ACCESS = "That key is valid but has no access to this model. Pick another one."
_QUOTA = "That account is out of quota. Check its billing, or use another key."

_BAD_KEY_TEXT = re.compile(
    r"api[ _-]?key not valid|invalid[ _-]api[ _-]key|incorrect api key|"
    r"unauthenticated|unauthorized|invalid authentication",
    re.IGNORECASE,
)
_NO_MODEL_TEXT = re.compile(
    r"model.{0,20}(not found|does not exist|not exist|unavailable|"
    r"no access|not allowed|decommissioned)|"
    r"(unknown|invalid|unsupported).{0,10}model",
    re.IGNORECASE,
)
_QUOTA_TEXT = re.compile(
    r"quota|insufficient[ _-]?(quota|balance|credit)|billing|resource[ _-]?exhausted",
    re.IGNORECASE,
)
# How each provider says "this model can't take pictures". Checked first: the
# fix is a different model, and the generic 400 text would blame the key.
_NO_IMAGES_TEXT = re.compile(
    r"image_url is only supported|image input is not supported|"
    r"does(?:n't| not) support (?:image|vision)|unknown variant\W+image_url|"
    r"vision is not supported|content must be a string|images? (?:are|is) not supported",
    re.IGNORECASE,
)
_NO_IMAGES = "That model can't look at pictures — pick a vision-capable model in Settings."


# Providers often name the replacement in the rejection itself — Google says
# "Please update your code to use models/gemini-3.6-flash". Repeating that back
# is far more use than "pick another one".
_SUGGESTED = re.compile(
    r"(?:use|try|switch to)\s+(?:models/)?([A-Za-z0-9][A-Za-z0-9._-]{3,60})",
    re.IGNORECASE,
)


def suggested_model(raw: str) -> str:
    match = _SUGGESTED.search(raw or "")
    return match.group(1).rstrip(".,;") if match else ""


def classify(status: int | None, raw: str) -> tuple[ErrorKind, str]:
    """Work out what kind of failure this is, and what to tell the user.

    Order matters, and one ordering the AI Calculator gets wrong: it maps HTTP
    400 to "that key looks malformed", which is right for Gemini and wrong for
    every OpenAI-compatible provider — Groq, DeepSeek and Mistral all answer
    400 or 404 for an unknown *model*. Telling someone their key is broken when
    the model name is the problem sends them off to re-copy a key that was fine.
    """
    from ..security import redact

    text = redact(raw or "")

    if _NO_IMAGES_TEXT.search(text):
        return "model", _NO_IMAGES
    if _NO_MODEL_TEXT.search(text):
        hint = suggested_model(text)
        return "model", (
            f"That model isn't available to this key — try {hint} instead."
            if hint else _NO_ACCESS
        )
    if status in (401, 403) or _BAD_KEY_TEXT.search(text):
        return "key", _KEY_REJECTED
    if status == 429:
        return "quota", (_QUOTA if _QUOTA_TEXT.search(text) else _RATE_LIMITED)
    if _QUOTA_TEXT.search(text):
        return "quota", _QUOTA
    if status == 404:
        return "model", _NO_ACCESS
    if status == 400:
        return "other", "That request was rejected. Check the key and the chosen model."
    if status in (500, 502, 503, 529):
        return "provider", "That provider is having trouble right now. Try again shortly."

    first_line = text.strip().splitlines()[0][:180] if text.strip() else "unknown error"
    return "other", f"Could not reach the model: {first_line}"


def friendly_key_error(status: int | None, raw: str) -> str:
    """Just the message. Kept for call sites that don't need the classification."""
    return classify(status, raw)[1]


def check_key_shape(api_key: str) -> str:
    """Cheap sanity checks, before spending a network round-trip on it."""
    key = (api_key or "").strip()
    if not key:
        raise LlmError("empty key", "Paste an API key first.")
    if len(key) > MAX_KEY_CHARS:
        raise LlmError("key too long", "That doesn't look like an API key.")
    if "\n" in key or " " in key:
        raise LlmError("key has whitespace",
                       "That key has a space or line break in it — paste it again.")
    return key


# --- speed hints -----------------------------------------------------------

# Matched against a model id in order, first hit wins. Names rather than an
# exhaustive list, because every provider renames its models every few months
# and an unknown model should render without a badge rather than disappear.
_SPEED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"opus|gpt-5|o[13]-|reasoner|large|ultra|pro\b"), Speed.DEEP),
    (re.compile(r"haiku|mini|flash|instant|8b|small|lite|nano|turbo"), Speed.FAST),
    (re.compile(r"sonnet|gpt-4|llama|mixtral|medium|chat"), Speed.BALANCED),
)


def speed_for(model_id: str) -> str:
    lowered = model_id.lower()
    for pattern, speed in _SPEED_PATTERNS:
        if pattern.search(lowered):
            return speed
    return ""


def pretty_model_name(model_id: str) -> str:
    """A readable label from an id like `claude-sonnet-5` or `gpt-4o-mini`."""
    cleaned = re.sub(r"[-_]", " ", model_id)
    cleaned = re.sub(r"\s+(latest|preview)$", "", cleaned)
    return cleaned[:1].upper() + cleaned[1:]
