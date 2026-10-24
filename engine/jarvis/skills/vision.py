"""Looking at the screen: one picture of one window, sent to the model on request.

The capture itself (which window, how, never to disk) is `jarvis/screen.py`.
This is the consent around it, which is the larger part:

* Its own permission, `screen_vision`, off by default — separate from the
  screenshot permission, which only ever saves to the user's own Pictures.
* A spoken confirmation every time, naming the window and the provider the
  picture goes to: "Send a picture of “Inbox – Outlook” to Google Gemini?"
* The internet permission and a mode that allows the model, both checked
  before anything is asked — there is no point offering to send a picture
  that cannot be sent.
* A red chip in the HUD for exactly as long as the request runs.

The audit log records the question, never the window's title or the answer:
both are what was on the screen.
"""

from __future__ import annotations

import logging

from ..permissions import Risk
from .registry import SkillContext, SkillResult, fail, ok, skill

log = logging.getLogger(__name__)

#: Longest window title read out in the confirmation.
_TITLE_CHARS = 60


def _short(title: str) -> str:
    title = " ".join(title.split())
    return title if len(title) <= _TITLE_CHARS else title[:_TITLE_CHARS - 1].rstrip() + "…"


def _prepare_look(args: dict, ctx: SkillContext) -> dict | SkillResult:
    """Decide what will be sent, and to whom, before asking."""
    from .. import llm, screen
    from ..config import settings
    from ..nlu.llm import brain
    from ..permissions import Capability, consent
    from .knowledge import _needs_key

    if not settings.assistant.may_use_model:
        mode = settings.assistant.mode
        return fail(f"I'm in {mode} mode, so I can't send a picture out.",
                    f"अभी {mode} mode चालू है, इसलिए तस्वीर नहीं भेज सकता।",
                    detail=f"mode {mode}")
    if not consent.allows(Capability.NETWORK):
        return fail("I need internet permission to look at the screen.",
                    "स्क्रीन देखने के लिए इंटरनेट की इजाज़त चाहिए।", detail="no network consent")
    if not brain.available:
        return _needs_key()

    question = (args.get("question") or "").strip() or (ctx.transcript or "").strip()
    provider = llm.selection.provider.label
    prepared = dict(args, question=question)

    window = None if args.get("whole_screen") else screen.target_window()
    if window is None:
        prepared["whole_screen"] = True
        ctx.prepared["target"] = "your screen"
        prepared["_prompt_en"] = f"Send a picture of your whole screen to {provider} to answer that?"
        prepared["_prompt_hi"] = f"पूरी स्क्रीन की तस्वीर {provider} को भेजूँ?"
        return prepared

    title = _short(window["title"])
    ctx.prepared.update(window=window["hwnd"], target=title)
    prepared["_prompt_en"] = f"Send a picture of “{title}” to {provider} to answer that?"
    prepared["_prompt_hi"] = f"“{title}” की तस्वीर {provider} को भेजूँ?"
    return prepared


@skill(
    name="look_at_screen",
    description=(
        "Look at the window the user is looking at — or the whole screen — and answer "
        "a question about it: read an error, summarise a page, explain what is shown. "
        "Sends one picture to the AI model after the user confirms."
    ),
    risk=Risk.CONFIRM,
    category="vision",
    params={
        "question": "What the user wants to know about what is on screen, in their words",
        "whole_screen": "True to look at every monitor instead of the front window",
    },
    examples=[
        "look at my screen", "what is on my screen", "screen pe kya hai",
        "what does this error on my screen mean", "summarise the page on my screen",
        "screen dekh ke batao",
    ],
    needs_network=True,
    network_label="Looking at the screen",
    network_label_hi="Screen dekhna",
    prepare=_prepare_look,
)
def look_at_screen(question: str = "", whole_screen: bool = False,
                   ctx: SkillContext = None) -> object:
    from .. import screen
    from ..bus import Event, bus
    from ..nlu.llm import brain

    prepared = ctx.prepared if ctx else {}
    hwnd = None if whole_screen else prepared.get("window")
    target = prepared.get("target") or "your screen"
    language = ctx.language if ctx else "en"

    bus.publish(Event.SCREEN_SHARE, active=True, target=target)
    try:
        image = screen.capture_window(hwnd) if hwnd else screen.capture_screen()
        if image is None:
            return fail("I couldn't capture the screen.", "स्क्रीन कैप्चर नहीं हो पाई।",
                        detail="capture failed")
        data, media_type = screen.encode(image)
        del image  # the pixels go no further than this request
        result = brain.ask_about_image(question or "What is on this screen?", data, media_type,
                                       language)
    finally:
        bus.publish(Event.SCREEN_SHARE, active=False, target=target)

    kind = "a window" if hwnd else "the whole screen"
    if result.error:
        if result.needs_key:
            from .knowledge import _needs_key

            return _needs_key()
        return fail(result.error, result.error, detail=f"looked at {kind}: failed")
    if not result.speech:
        return fail("I couldn't make anything of it.", "उसमें से कुछ समझ नहीं आया।",
                    detail=f"looked at {kind}: no answer")
    return ok(result.speech, result.speech, detail=f"looked at {kind}")
