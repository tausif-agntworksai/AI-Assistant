"""The listening state machine — where every part of the assistant meets.

    IDLE ──wake word / hotkey / HUD──▶ LISTENING ──trailing silence──▶ THINKING
    THINKING ──rules or Claude──▶ ACTING ──▶ SPEAKING ──▶ IDLE
                                              │
                                              └──▶ FOLLOW-UP (no wake word)

Voice, `--text`, and the HUD all funnel into `handle_text()`, so testing a
command from the CLI exercises exactly the path a spoken command takes. Only
the way the words arrive differs.

Two things here exist specifically so nobody has to repeat themselves:

  **The follow-up window.** For a few seconds after Jarvis finishes speaking,
  it keeps listening without the wake word. A correction ("nahi, chrome") or a
  second command lands immediately instead of needing "hey jarvis" again.

  **Re-decode before giving up.** A transcript that matches no skill is
  evidence of a mishearing, not of a missing feature. The same audio — still
  in memory — goes back through the larger speech model before the assistant
  admits defeat, and only then does it ask you to say it again.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import net, winutil
from .announce import set_handler as set_announce_handler
from .audio.capture import AudioCapture, FrameAccumulator, RingBuffer, rms_level
from .audio.earcon import Acknowledger
from .audio.enhance import is_too_quiet
from .audio.player import AudioPlayer
from .audio.turn import create_turn_detector
from .audio.vad import SegmentResult, SpeechSegmenter, create_vad, segmenter_from_config
from .audio.wakeword import create_wakeword
from .bus import Event, State, bus
from .cancel import CancelToken, Cancelled, control, is_stop_request, token_or_never
from .config import settings
from .context import (TurnMemory, repair_referent_args,
                      resolve_object_pronoun, resolve_pronouns)
from .metrics import TurnTimer
from .voice import voice
from .nlu.confirm import is_affirmative, is_negative
from .nlu.rules import route
from .permissions import Capability, Risk, consent, gate
from .reply_stream import StreamedReply
from .security import session
from .skills import load_all, registry
from .skills.registry import SkillContext

log = logging.getLogger(__name__)

# How often to push a microphone level to the HUD (in captured blocks).
_LEVEL_EVERY = 8

# How many consecutive misheard utterances to ask about before going quiet.
# Past this the problem is the microphone or the room, and repeating "sorry?"
# at someone is worse than silence.
_MAX_REASKS = 2

# How many follow-ups may run back to back before the wake word is needed
# again. Each reply arms the next window, so without a cap one detection can
# hold the microphone open for as long as anything nearby keeps talking.
_MAX_FOLLOWUP_CHAIN = 3

# In a follow-up window nobody has said the wake word, so the audio is as
# likely to be the room as the user. Anything that doesn't match a skill
# offline has to clear this decoder confidence before it is allowed to reach
# the model — otherwise it is discarded as noise, silently.
_FOLLOWUP_BRAIN_CONFIDENCE = 0.75

# How long a typed command's confirmation waits for a click. Longer than the
# spoken window: reading a prompt and reaching for the mouse takes longer than
# saying "haan".
_SCREEN_CONFIRM_SEC = 30.0


@dataclass
class Turn:
    """What one utterance amounted to.

    `understood` is the interesting field: it separates "I did something"
    from "those were words but they meant nothing to me", which is the signal
    used to re-decode the audio rather than blame the user.
    """

    reply: str = ""
    understood: bool = False
    skill: str = ""
    #: How this turn was resolved: "rule" or "example" (offline, free and
    #: instant), "llm" (a model was asked), or "local" (the engine's own
    #: canned words, like asking you to repeat). Surfaced in the HUD so the
    #: split between local and paid work is visible rather than a claim.
    via: str = ""
    #: The user called this turn off. Whoever said "stop" already got the
    #: reply, so a cancelled turn ends quietly: no words, no follow-up window.
    cancelled: bool = False
    #: What was already said while the model was still writing — the whole
    #: answer when it didn't act, or a preamble when it did. `reply` is then
    #: only what is left to say.
    streamed: str = ""
    #: The `StreamedReply` behind `streamed`, so the caller can end the turn
    #: when its speaking ends.
    stream: Any = field(default=None, repr=False, compare=False)


class Orchestrator:
    def __init__(self) -> None:
        self.cfg = settings
        self.capture: AudioCapture | None = None
        self.player = AudioPlayer(settings.audio.output_device)
        self.speaker = None
        self.transcriber = None
        self.wake = None
        self.vad = None
        #: The semantic end-of-turn check, or None when silence alone decides.
        self.turn_detector = None
        self.segmenter: SpeechSegmenter | None = None
        self.acknowledger = Acknowledger(
            self.player, settings.wake_word.acknowledge
        )

        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._trigger = threading.Event()  # hotkey / HUD asked us to listen
        self._speak_lock = threading.RLock()
        self._busy = threading.Lock()  # one utterance handled at a time
        self._audio_lock = threading.RLock()
        self._awaiting_confirmation = False
        #: Where the turn being handled came from: "voice", "hud" or "text".
        #: Only a voice turn may listen for its confirmation — any other runs
        #: off the listen thread, where reading the microphone would split the
        #: frames with the listen loop.
        self._turn_source = "voice"
        #: An answer clicked on screen. It wins over waiting to hear one.
        self._screen_answer: bool | None = None
        self._screen_answered = threading.Event()
        #: The most recent streamed reply, so "stop" can reach one that is
        #: still being written as well as one that is still being said.
        self._streaming: StreamedReply | None = None
        #: The wake word cut off a streamed reply: the listen loop starts
        #: listening at once instead of draining what the user is saying.
        self._barge_in = False
        self._want_audio = False
        self._followup_until = 0.0
        self._in_followup = False
        self._followup_chain = 0
        #: Monotonic marks for the two stages that finish before there is an
        #: utterance to time. `_woke_at` is unset for the hotkey, the HUD and
        #: follow-ups, none of which involve the wake word at all.
        self._woke_at = 0.0
        self._listening_at = 0.0
        self._misses = 0
        self._recent_peak = 0.0
        self._quiet_warned = False
        self.last_language = "en"
        #: What we were just talking about, so "tell her I'll be late" has
        #: somebody to be about. Short-lived and never persisted.
        self.memory = TurnMemory()

    # -- lifecycle ----------------------------------------------------------

    def start(self, with_audio: bool = True) -> None:
        bus.set_state(State.STARTING)
        load_all()

        from .app_index import app_index
        from .skills.productivity import restore_timers
        from .tts import create_speaker

        app_index.build()
        restore_timers()

        self.speaker = create_speaker(self.cfg.tts, player=self.player)
        # Renders in the background: the chime covers every wake word until
        # the spoken cues are ready, so nothing waits on this.
        self.acknowledger.prepare()
        set_announce_handler(self._on_announcement)
        gate.set_confirmer(self._confirm_by_voice if with_audio else self._confirm_headless)

        self._want_audio = with_audio
        if not with_audio:
            bus.set_state(State.IDLE)
            log.info("Engine ready (text mode — no microphone)")
            return

        from .stt import create_transcriber

        self.transcriber = create_transcriber(self.cfg.stt)
        self.wake = (
            create_wakeword(
                self.cfg.wake_word.model, self.cfg.wake_word.threshold,
                self.cfg.wake_word.cooldown_sec,
                self.cfg.wake_word.confirm_frames,
                self.cfg.wake_word.confirm_window,
            )
            if self.cfg.wake_word.enabled
            else None
        )
        if not self.cfg.wake_word.enabled:
            log.info("Wake word disabled by config — use the hotkey or the HUD")
        self.vad = create_vad(self.cfg.vad.backend)
        self.turn_detector = create_turn_detector(self.cfg.vad.turn_detector,
                                                  threads=self.cfg.stt.cpu_threads)
        self.segmenter = self._make_segmenter()

        # Load the Whisper weights now, so the first real command isn't
        # waiting on a 500 MB download and a model build.
        threading.Thread(target=self._warmup, name="warmup", daemon=True).start()

        if self._may_listen():
            self._start_audio()
        else:
            log.info("Microphone held closed — %s", self._blocked_reason())

        bus.set_state(State.IDLE)
        trigger = "say 'hey jarvis'" if self._wake_available else "use the hotkey"
        log.info("Engine ready — %s to talk", trigger)

    def _make_segmenter(self, no_speech_timeout_sec: float | None = None) -> SpeechSegmenter:
        return segmenter_from_config(
            self.vad, self.cfg.vad, self.cfg.audio.sample_rate,
            turn_detector=self.turn_detector,
            no_speech_timeout_sec=no_speech_timeout_sec,
        )

    @property
    def _wake_available(self) -> bool:
        return bool(getattr(self.wake, "available", False))

    def _warmup(self) -> None:
        try:
            self.transcriber.warmup()
        except Exception as exc:  # noqa: BLE001
            log.warning("Speech model warmup failed: %s", exc)

    def stop(self) -> None:
        self._stop_audio()
        if self.speaker:
            self.speaker.close()
        self.player.close()
        set_announce_handler(None)
        gate.set_confirmer(None)
        log.info("Engine stopped")

    def cancel_current_turn(self, reason: str = "user") -> bool:
        """Stop what is running and stop talking about it.

        Both halves matter. Cancelling the turn without stopping playback
        leaves the assistant cheerfully finishing a sentence about something it
        has abandoned; stopping playback without cancelling the turn is what
        barge-in did before this existed, and the work carried on unseen.

        Returns whether there was anything to stop, so a caller can tell
        "cancelled" from "nothing was happening".
        """
        fired = control.cancel_current(reason)
        self._stop_speech()
        self.player.stop()
        bus.publish(Event.CANCELLED, reason=reason, was_running=fired)
        if not fired:
            bus.set_state(State.IDLE)
        log.info("Cancel requested (%s) — %s", reason,
                 "a turn was stopped" if fired else "nothing was running")
        return fired

    def stop_speaking(self) -> None:
        """The HUD's "stop talking": silence, without calling the turn off."""
        self._stop_speech()

    def _stop_speech(self) -> None:
        """Cut off what is being said — including a reply still being written."""
        reply = self._streaming
        if reply is not None:
            reply.cancel()
        if self.speaker is not None:
            self.speaker.stop()

    def trigger_listen(self) -> None:
        """Start listening without the wake word (hotkey or HUD button)."""
        self._trigger.set()

    # -- the microphone gate ------------------------------------------------
    #
    # Two independent reasons the microphone may stay shut, and neither is a
    # setting buried in the UI: nobody is signed in, or the microphone
    # permission was never granted. An assistant that keeps listening through
    # either of those would make its own sign-in screen decorative.

    def _may_listen(self) -> bool:
        if not self._want_audio:
            return False
        if not consent.allows(Capability.MICROPHONE):
            return False
        if self.cfg.security.session_required and not session.active:
            return False
        return True

    def _blocked_reason(self) -> str:
        if not consent.allows(Capability.MICROPHONE):
            return "microphone permission not granted"
        if self.cfg.security.session_required and not session.active:
            return "waiting for sign-in"
        return "audio disabled"

    @property
    def listening_enabled(self) -> bool:
        return self.capture is not None and self.capture.running

    def resume(self) -> None:
        """Called after a successful sign-in, or after permissions change."""
        if self._may_listen():
            self._start_audio()
        else:
            log.info("Not resuming the microphone — %s", self._blocked_reason())

    def pause(self) -> None:
        """Called on sign-out. Releases the microphone, not just the routing."""
        self._stop_audio()
        bus.set_state(State.IDLE)

    def apply_consent(self) -> None:
        """Re-evaluate the microphone after the permission screen was used."""
        if self._may_listen():
            self._start_audio()
        else:
            self._stop_audio()

    def _start_audio(self) -> None:
        with self._audio_lock:
            if self.capture is not None and self.capture.running:
                return
            self.capture = AudioCapture(
                device=self.cfg.audio.input_device,
                sample_rate=self.cfg.audio.sample_rate,
                block_size=self.cfg.audio.block_size,
            )
            try:
                self.capture.start()
            except Exception as exc:  # noqa: BLE001
                self.capture = None
                log.error("Could not open the microphone: %s", exc)
                bus.publish(Event.ERROR, message=f"Microphone unavailable: {exc}")
                return

            self._running.set()
            self._thread = threading.Thread(target=self._loop, name="listen", daemon=True)
            self._thread.start()
            log.info("Microphone open — listening")

    def _stop_audio(self) -> None:
        with self._audio_lock:
            self._running.clear()
            if self.capture:
                self.capture.stop()
                self.capture = None
            thread, self._thread = self._thread, None
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def microphone_health(self) -> dict[str, Any]:
        """What the HUD shows when someone asks "why can't it hear me?"."""
        capture = self.capture
        return {
            "open": bool(capture and capture.running),
            "reason": None if self.listening_enabled else self._blocked_reason(),
            "recent_peak": round(self._recent_peak, 4),
            "too_quiet": self._quiet_warned,
            "overflows": getattr(capture, "overflow_count", 0),
            "dropped": getattr(capture, "dropped_blocks", 0),
            "wake_word": self._wake_available,
        }

    # -- the audio loop -----------------------------------------------------

    def _loop(self) -> None:
        capture = self.capture
        if capture is None:
            return
        ww_frames = FrameAccumulator(getattr(self.wake, "frame_size", 1280))
        vad_frames = FrameAccumulator(self.vad.frame_size)
        preroll = RingBuffer(
            int(self.cfg.audio.sample_rate * self.cfg.vad.preroll_ms / 1000)
        )
        listening = False
        block_count = 0

        for block in capture.blocks():
            if not self._running.is_set():
                break

            block_count += 1
            if block_count % _LEVEL_EVERY == 0:
                level = rms_level(block)
                self._recent_peak = max(self._recent_peak * 0.995, level)
                bus.publish(Event.LEVEL, level=level)

            # Our own acknowledgement is playing. Drop these frames rather
            # than transcribe them: the cue is the assistant's voice, not
            # the user's, and it would otherwise arrive at Whisper glued to
            # the front of the command as "Yes? chrome kholo".
            if self.player.is_earcon:
                continue

            # Barge-in: the wake word cuts off a reply that's still playing.
            if self.player.is_playing:
                if listening:
                    # Playback started after we'd already begun listening —
                    # the user got in during synthesis. They take priority, so
                    # stop talking and fall through to keep capturing them.
                    log.info("Reply cut short — already listening to the user")
                    self._stop_speech()
                else:
                    if self.cfg.tts.barge_in and self._wake_available:
                        for frame in ww_frames.push(block):
                            if self.wake.triggered(frame):
                                log.info("Barge-in — stopping playback")
                                self._stop_speech()
                                self._begin_listening(preroll, vad_frames)
                                listening = True
                                break
                    continue

            if not listening:
                preroll.push(block)

                if self._trigger.is_set():
                    self._trigger.clear()
                    self._begin_listening(preroll, vad_frames)
                    listening = True
                    continue

                # Follow-up: for a few seconds after speaking we accept a
                # reply without the wake word, so "no, the other one" works
                # the way it would with a person.
                if time.monotonic() < self._followup_until:
                    self._followup_until = 0.0
                    self._begin_listening(preroll, vad_frames, follow_up=True)
                    listening = True
                    continue

                if self._wake_available:
                    for frame in ww_frames.push(block):
                        if self.wake.triggered(frame):
                            self._woke_at = time.monotonic()
                            self._acknowledge()
                            self._begin_listening(preroll, vad_frames)
                            listening = True
                            break
                continue

            # LISTENING — accumulate until the segmenter says the utterance ended.
            for frame in vad_frames.push(block):
                result = self.segmenter.push(frame)
                if result in (SegmentResult.WAITING, SegmentResult.SPEAKING):
                    continue

                listening = False
                audio = self.segmenter.audio
                preroll.clear()
                ww_frames.reset()
                vad_frames.reset()

                if result in (SegmentResult.COMPLETE, SegmentResult.TIMEOUT):
                    self._process_utterance(audio, truncated=result is SegmentResult.TIMEOUT)
                else:
                    log.debug("Utterance discarded (%s)", result.value)
                    bus.set_state(State.IDLE)

                if self._barge_in:
                    # The wake word cut off a reply the model was still
                    # writing. The user is already talking: listen now, and
                    # keep the audio that has queued up since.
                    self._barge_in = False
                    self._begin_listening(preroll, vad_frames)
                    listening = True
                    break
                if self.capture:
                    self.capture.drain()  # don't transcribe our own reply
                break

        log.debug("Listen loop finished")

    def _begin_listening(
        self,
        preroll: RingBuffer,
        vad_frames: FrameAccumulator,
        follow_up: bool = False,
    ) -> None:
        vad_frames.reset()
        # A follow-up gets a short patience: if nobody speaks we should be back
        # to idle quickly rather than sitting with the microphone open.
        self.segmenter = self._make_segmenter(
            no_speech_timeout_sec=self.cfg.assistant.followup_sec if follow_up else None
        )
        self.segmenter.reset(preroll=preroll.read())
        preroll.clear()
        self._in_followup = follow_up
        # Everything between the wake word firing and this instant is dead
        # time: the acknowledgement is playing and its frames are dropped, so
        # anything said over it is lost. Worth measuring precisely because it
        # is the one part of the turn that buys the user nothing.
        self._listening_at = time.monotonic()
        bus.set_state(State.LISTENING, follow_up=follow_up)

    def _acknowledge(self) -> None:
        """Tell the user, out loud, that the wake word landed.

        This used to be a log line and nothing else. The orb changed colour,
        which is no use at all when the window is hidden in the tray — so
        there was no way to tell whether you had been heard, and the natural
        response is to say it again.
        """
        bus.publish(Event.LOG, message="wake word detected")
        self.acknowledger.play(self.last_language)

    def _open_followup(self) -> None:
        """Arm the follow-up so the listen loop picks it up on its next block.

        This is a latch, not the window itself: the loop consumes it within a
        block or two and then hands the actual waiting to a segmenter built
        with `followup_sec` of patience. Keeping the latch short-lived means a
        stale arm can't reopen the microphone minutes later.
        """
        if float(self.cfg.assistant.followup_sec) <= 0 or not self.listening_enabled:
            return
        # A follow-up that produced another reply arms the next one, so a room
        # with a television in it can keep the microphone open indefinitely
        # without anyone ever saying the wake word. After a few links the
        # chain is no longer a conversation, so it ends and the wake word is
        # required again.
        if self._followup_chain >= _MAX_FOLLOWUP_CHAIN:
            log.debug("Follow-up chain capped — wake word required again")
            self._followup_chain = 0
            return
        self._followup_until = time.monotonic() + 1.0

    # -- processing ---------------------------------------------------------

    def _stt_hint(self) -> str:
        """Vocabulary to bias the decoder toward — the apps on this machine.

        Whisper mangles proper nouns it has no reason to expect. Telling it
        that "Obsidian" and "Rufus" are words that exist here turns a whole
        class of "it never opens the right app" into a solved problem.
        """
        try:
            from .app_index import app_index

            names = [e.name for e in app_index.entries[:14]]
            return ", ".join(names)
        except Exception:  # noqa: BLE001
            return ""

    def _process_utterance(self, audio: np.ndarray, truncated: bool = False) -> None:
        bus.set_state(State.THINKING)
        follow_up, self._in_followup = self._in_followup, False
        timer = TurnTimer()
        timer.note(follow_up=follow_up)

        # The microphone half of the turn, which happened before this timer
        # existed. Consumed rather than read, so a second utterance can't
        # inherit the first one's wake mark.
        woke_at, self._woke_at = self._woke_at, 0.0
        listening_at, self._listening_at = self._listening_at, 0.0
        if woke_at and listening_at:
            timer.mark_earlier("wake", listening_at - woke_at)
        if listening_at:
            timer.mark_earlier("record", time.monotonic() - listening_at)

        # How this utterance was endpointed. `record` is usually the largest
        # item in the budget after recognition, and most of it is the silence
        # we wait through to be sure the user has stopped. Deciding whether
        # decoding can start before that wait is over turns on one question —
        # how often people go quiet mid-sentence — and this is where the
        # answer accumulates.
        segmenter = self.segmenter
        if segmenter is not None:
            timer.note(endpoint_ms=round(segmenter.endpoint_ms),
                       endpoint_by=segmenter.ended_by,
                       settled=segmenter.settled,
                       pauses=segmenter.long_pauses,
                       longest_pause_ms=round(segmenter.longest_pause_ms))
            if segmenter.turn_probability is not None:
                timer.note(turn_p=round(segmenter.turn_probability, 2),
                           turn_ms=round(segmenter.turn_ms))

        if is_too_quiet(audio, self.cfg.audio.sample_rate):
            self._warn_quiet_microphone()

        hint = self._stt_hint()
        try:
            with timer.stage("stt"):
                if follow_up:
                    # Nobody said the wake word, so this is as likely to be the
                    # room as the user: the fast pass either routes or the
                    # audio is dropped. Paying for the accurate model first
                    # spent five seconds of CPU on the television.
                    transcript = self._transcribe_fast(audio, hint=hint)
                else:
                    transcript, fast_only = self._transcribe_routed(audio, hint)
                    timer.note(fast_only=fast_only)
        except Exception as exc:  # noqa: BLE001
            log.exception("Transcription failed")
            bus.publish(Event.ERROR, message=f"transcription failed: {exc}")
            bus.set_state(State.IDLE)
            return

        if transcript.is_empty:
            self._not_understood(heard_something=transcript.filtered)
            return

        bus.publish(Event.TRANSCRIPT, text=transcript.text, language=transcript.language,
                    confidence=transcript.language_probability,
                    accuracy=round(transcript.confidence, 3), truncated=truncated)

        language = self._resolve_language(transcript)

        # In a follow-up nobody said the wake word, so this audio is as likely
        # to be the room as the user. Route it offline first and let it reach
        # the model only if it either matched a skill or came back clearly
        # heard; anything else is discarded without a word. Speaking "sorry,
        # say that again?" at a conversation the user isn't having with us is
        # exactly what "it wakes up on its own" feels like from the outside.
        if follow_up:
            turn = self._handle(transcript.text, language, source="voice",
                                resolve=False, local_only=True, timer=timer)
            if not turn.understood and transcript.confidence < _FOLLOWUP_BRAIN_CONFIDENCE:
                log.info("Follow-up audio discarded as noise: %r (confidence %.2f)",
                         transcript.text[:60], transcript.confidence)
                self._followup_chain = 0
                bus.set_state(State.IDLE)
                return
            if not turn.understood:
                turn = self._handle(transcript.text, language, source="voice",
                                    resolve=False, timer=timer, speech=True)
        else:
            turn = self._handle(transcript.text, language, source="voice",
                                resolve=False, timer=timer, speech=True)

        # Words that route to nothing are usually the wrong words. The audio is
        # still here, so ask the bigger model before asking the user. Not worth
        # the second pass on a follow-up: that audio has already failed the
        # noise check above, and re-decoding costs seconds.
        if turn.cancelled:
            # "Stop" already answered for itself. No re-decode, no words, and
            # no follow-up window for a turn the user called off.
            timer.note(cancelled=True)
            timer.done()
            self._followup_chain = 0
            bus.set_state(State.IDLE)
            return

        if not turn.understood and not follow_up:
            with timer.stage("stt"):
                turn = self._retry_with_better_hearing(audio, transcript, hint, turn)

        if turn.understood:
            self._misses = 0

        self._followup_chain = self._followup_chain + 1 if follow_up else 0

        timer.note(via=turn.via, skill=turn.skill,
                   understood=turn.understood, words=len(transcript.text.split()))

        if turn.reply:
            # Speak on a worker thread so the listen loop keeps consuming audio
            # while the reply plays. Blocking here would park the only thread
            # that can notice the wake word, which is what barge-in needs.
            #
            # The timer goes with it, and the turn is logged once the first
            # sound reaches the speakers. Synthesis is the last thing the user
            # waits through, so a turn logged before it would be reporting a
            # wait nobody had — but only up to *first audio*, never the length
            # of the reply itself, which they are no longer waiting on.
            self.speak_async(turn.reply, self.last_language, via=turn.via,
                             timer=timer)
            return

        if turn.streamed:
            # Already being said, sentence by sentence, as the model wrote it.
            self._end_streamed_turn(turn.stream, timer)
            return

        # Nothing to say, so the turn ends here rather than at first audio.
        timer.done()

        if not turn.understood:
            if follow_up:
                self._followup_chain = 0
                bus.set_state(State.IDLE)
            else:
                self._not_understood(heard_something=True)
        else:
            bus.set_state(State.IDLE)
            self._open_followup()

    def _retry_with_better_hearing(
        self,
        audio: np.ndarray,
        first: Any,
        hint: str,
        turn: Turn,
    ) -> Turn:
        """Second opinion from the accurate model, on the same recording."""
        escalate = getattr(self.transcriber, "escalate", None)
        if not callable(escalate):
            return turn

        from .nlu.normalize import normalize

        try:
            better = escalate(audio, self.cfg.audio.sample_rate,
                              previous=first, hint=hint)
        except Exception as exc:  # noqa: BLE001
            log.warning("Re-decode failed: %s", exc)
            return turn

        if better.is_empty or normalize(better.text) == normalize(first.text):
            return turn

        log.info("Re-decoded %r as %r", first.text, better.text)
        bus.publish(Event.TRANSCRIPT, text=better.text, language=better.language,
                    confidence=better.language_probability,
                    accuracy=round(better.confidence, 3), corrected=True)
        language = self._resolve_language(better)
        return self._handle(better.text, language, source="voice", resolve=False,
                            speech=True)

    def _warn_quiet_microphone(self) -> None:
        if self._quiet_warned:
            return
        self._quiet_warned = True
        log.warning("Microphone input is very quiet — recognition will suffer")
        bus.publish(
            Event.ERROR,
            message="Your microphone is very quiet. Raise its level in Windows "
                    "sound settings, or pick a different one with --list-devices.",
        )

    def _not_understood(self, heard_something: bool) -> None:
        """Say "again?" and keep listening, rather than silently giving up.

        The old behaviour dropped straight back to idle, which is why the same
        command had to be said three times: each attempt needed a fresh wake
        word, and nothing ever told the user it had failed.
        """
        if not heard_something:
            log.debug("Nothing intelligible in the utterance")
            bus.set_state(State.IDLE)
            return

        self._misses += 1
        hi = self.last_language.startswith("hi")

        if self._misses > _MAX_REASKS:
            # Say so once and stop. Past this the microphone or the room is the
            # problem, and a third "sorry?" only makes that more annoying.
            log.info("Giving up after %d unclear utterances", self._misses)
            self._misses = 0
            self.speak_async(
                "मैं ये समझ नहीं पाया।" if hi else "I didn't catch that one.",
                self.last_language, via="local",
            )
            return

        prompt = "फिर से बोलिए?" if hi else "Sorry — say that again?"
        bus.publish(Event.LOG, message="asked for a repeat", misses=self._misses)
        self.speak_async(prompt, self.last_language, via="local")

    def handle_text(self, text: str, language: str = "en", source: str = "text",
                    dry_run: bool = False, *, speak: bool = False) -> str:
        """Turn an utterance into an action and/or a spoken reply.

        The one place voice, CLI and HUD input converge — which is what makes
        `--text` a faithful rehearsal of the spoken path.

        Timed like a spoken turn, minus the microphone: `--text "chrome kholo"`
        is the cheapest way to measure routing and execution on a machine,
        with none of the variance a real utterance brings.

        `speak` says the reply as well (the HUD) rather than only returning it
        (the CLI prints it). It is also what lets a model's answer be streamed:
        only a reply that will be said can start before it is finished. The
        return value is everything the turn said, streamed part included.
        """
        timer = TurnTimer()
        speak = speak and not dry_run
        turn = self._handle(text, language, source, dry_run, timer=timer, speech=speak)
        timer.note(via=turn.via, skill=turn.skill, understood=turn.understood)
        if turn.cancelled:
            timer.note(cancelled=True)
            bus.set_state(State.IDLE)
            timer.done()
        elif speak and turn.reply:
            # Nobody is talking to a typed command, so no follow-up window.
            self.speak_async(turn.reply, self.last_language, via=turn.via,
                             timer=timer, followup=False)
        elif speak and turn.streamed:
            self._end_streamed_turn(turn.stream, timer, followup=False)
        else:
            timer.done()
        return " ".join(part for part in (turn.streamed, turn.reply) if part)

    def _handle(self, text: str, language: str = "en", source: str = "text",
                dry_run: bool = False, resolve: bool = True,
                local_only: bool = False, timer: TurnTimer | None = None,
                speech: bool = False) -> Turn:
        """`resolve=False` means the caller already decided the language.

        The voice path has Whisper's own label and its confidence to work
        with; re-running detection here would throw both away and reach a
        different answer from the same words.

        `timer` is threaded through rather than wrapped around the call so
        that deciding *what* to do and actually *doing* it are measured
        separately. Wrapping this method counted skill execution as routing
        time, which made the router look like the expensive part when it
        costs a fraction of a millisecond.

        `speech` says the caller will speak the reply, which allows the
        model's answer to be streamed straight into speech (see `_ask_brain`).
        """
        text = (text or "").strip()
        if not text:
            return Turn()

        timer = timer or TurnTimer()

        if resolve:
            language = self._resolve_language(None, language, text)
        self.last_language = language

        # Before routing, because the matcher never sees pronouns: normalise
        # strips them and the example matcher lists them as stopwords.
        # Checked *above* the turn lock, and before anything else touches the
        # words. A cancellation that waits its turn arrives after the thing it
        # was meant to stop has already finished, which is the same as not
        # having a stop button at all.
        if control.active and is_stop_request(text):
            self.cancel_current_turn()
            return Turn(reply=("ठीक है, रोक दिया।" if language.startswith("hi")
                               else "Stopped."),
                        understood=True, via="local")

        spoken = text
        text = resolve_pronouns(text, self.memory)
        text = resolve_object_pronoun(text, self.memory)
        ctx = SkillContext(language=language, transcript=text, source=source,
                           dry_run=dry_run, account=session.account,
                           recent=self.memory.snapshot())

        # The turn lock first, then the cancellable slot. The other way round, a
        # turn still queued for the lock claimed the slot from the one actually
        # running, and "stop" then cancelled the wrong turn.
        try:
            with self._busy, control.turn() as token:
                self._turn_source = source
                with timer.stage("route"):
                    intent = route(text, threshold=float(self.cfg.brain.rules_threshold))

                if intent is not None:
                    repair_referent_args(intent.args, spoken, self.memory)
                    decision = intent.decision()
                    log.info("Routed locally: %s", intent)
                    bus.publish(Event.ACTION, skill=intent.skill, args=intent.args,
                                via=intent.matched_by, decision=decision)
                    timer.note(risk=decision["risk_level"],
                               path=decision["execution_path"],
                               confidence=decision["confidence"])
                    token.check()
                    bus.set_state(State.ACTING)
                    with timer.stage("act"):
                        result = registry.execute(intent.skill, intent.args, ctx)
                    self.memory.record(intent.skill, result.data, result.ok)
                    # A skill that did its job and said nothing still deserves a
                    # word — silence after "next track" is indistinguishable from
                    # not having been heard.
                    spoken = voice.compose(result.text(language), language,
                                           acted=result.ok)
                    return Turn(reply=spoken, understood=True,
                                skill=intent.skill, via=intent.matched_by)

                if local_only:
                    # The caller wants to know whether the offline rules recognise
                    # this, and nothing more. Used by the follow-up path to tell a
                    # command from the room's background conversation before
                    # spending a model call on it.
                    return Turn()

                turn = self._ask_brain(text, language, ctx, timer, token, speech=speech)
        except Cancelled as exc:
            # Raised at a checkpoint, never mid-action. Caught here so it can't
            # escape into the listen loop, which would leave the mic deaf.
            log.info("Turn called off (%s) — nothing further runs", exc.reason)
            return Turn(understood=True, via="local", cancelled=True)

        # Voice keeps its silence here on purpose: the caller still has the
        # recording and will re-decode it before saying anything. Typed input
        # has nothing left to try, so it gets an answer rather than nothing.
        if not turn.understood and not turn.reply and source != "voice":
            turn.reply = ("मैं ये समझ नहीं पाया।" if language.startswith("hi")
                          else "I didn't catch that one.")
            turn.via = "local"
        return turn

    def _ask_brain(self, text: str, language: str, ctx: SkillContext,
                   timer: TurnTimer | None = None,
                   token: CancelToken | None = None,
                   speech: bool = False) -> Turn:
        """Ask the model, run what it chose, and say what happened.

        With `speech` (and streaming switched on), the model's answer is
        spoken sentence by sentence while it is still being written. One rule
        governs the overlap: **speech yields to action**. The moment the model
        starts calling a tool its own words stop — the skill's result is the
        accurate account of what happened, the model's preamble only a
        prediction of it — and the tools run only once the stream is over.
        """
        from .nlu.llm import brain

        timer = timer or TurnTimer()
        token = token_or_never(token)

        if not self.cfg.assistant.may_use_model:
            # `fast` and `offline` stop here by design. Saying so plainly beats
            # silence: the command was heard and understood to be one the rules
            # don't cover, which is a different thing from not being heard.
            mode = self.cfg.assistant.mode
            log.info("Model skipped — %s mode", mode)
            return Turn(
                reply=("अभी fast mode चालू है, इसलिए ये सवाल नहीं भेज सकता।"
                       if language.startswith("hi")
                       else f"I'm in {mode} mode, so I can't send that one out. "
                            "Computer commands still work."),
                understood=True, via="local",
            )

        if not brain.available:
            # The rules didn't recognise it and there is no model to ask. Say so
            # once and point at the fix, rather than going quiet and leaving the
            # user to conclude the assistant is broken — this is the normal
            # state of a fresh install, not a fault.
            log.info("No local rule matched and no model key is set: %r", text)
            bus.publish(Event.NEEDS_KEY, reason="no-api-key", transcript=text[:200])
            return Turn(
                reply=("इसके लिए मुझे एक AI key चाहिए। Settings खोल दी है।"
                       if language.startswith("hi")
                       else "I need an AI key for that one — I've opened settings."),
                understood=True, via="local",
            )

        if not consent.allows(Capability.NETWORK):
            log.info("Brain skipped — internet permission not granted")
            return Turn(
                reply=("इंटरनेट की इजाज़त नहीं है, इसलिए ये समझ नहीं पाया।"
                       if language.startswith("hi")
                       else "I need internet permission to work that one out."),
                understood=True,
            )

        # Checked here rather than left to the provider's own timeout. Offline,
        # the request would hang for however long the HTTP client waits and then
        # surface as a connection error, so the user gets a long silence
        # followed by something that sounds like a bug. This is immediate, and
        # it says which half of the assistant still works.
        if not net.is_online():
            log.info("Brain skipped — no connectivity")
            return Turn(
                reply=("इसके लिए इंटरनेट चाहिए और अभी connection नहीं है। "
                       "कंप्यूटर के काम — apps, volume, brightness, timer — "
                       "सब चल रहे हैं।"
                       if language.startswith("hi")
                       else "That one needs the internet, and there's no "
                            "connection right now. Everything on your computer "
                            "still works — apps, volume, brightness, timers."),
                understood=True, via="local",
            )

        bus.set_state(State.THINKING)
        reply = self._stream_for(language) if speech and not ctx.dry_run else None
        if reply is None:
            with timer.stage("brain"):
                result = brain.interpret(text, language, self._live_context(text))
        else:
            result = self._interpret_streamed(text, language, reply, timer, token)
        # Stopped while the model was thinking: neither its words nor its
        # actions are wanted any more.
        token.check()

        said = reply.text if reply is not None else ""
        if said:
            # The whole of what was streamed, under the same id as its parts,
            # so the HUD can settle the bubble it has been growing.
            bus.publish(Event.REPLY, text=said, language=language, via="llm",
                        reply_id=reply.reply_id, streamed=True, spoken=reply.spoken)

        if result.error:
            if result.error_kind == "network":
                # Better evidence about the connection than any probe, and it
                # arrived for free. The next skill that cares re-checks.
                net.note_failure()
            bus.publish(Event.ERROR, message=result.error)
            if said:
                # Part of the answer was already spoken: say why it stopped,
                # not that the model was never reached.
                return Turn(reply=("कनेक्शन बीच में टूट गया।" if language.startswith("hi")
                                   else "I lost the connection there."),
                            understood=True, streamed=said, stream=reply)
            return Turn(
                reply=("अभी दिमाग़ काम नहीं कर रहा।" if language.startswith("hi")
                       else "I couldn't reach my brain just now."),
                understood=True,
            )

        replies: list[str] = []
        for action in result.actions:
            # The model call can take seconds, and "stop" may have arrived
            # while it ran. Its actions are what must not happen afterwards.
            token.check()
            bus.publish(Event.ACTION, skill=action.skill, args=action.args, via="llm")
            bus.set_state(State.ACTING)
            with timer.stage("act"):
                outcome = registry.execute(action.skill, action.args, ctx)
            self.memory.record(action.skill, outcome.data, outcome.ok)
            spoken = outcome.text(language)
            if spoken:
                replies.append(spoken)

        # Claude's own words only get spoken when it didn't take an action —
        # otherwise the skill's confirmation is the more accurate reply. And
        # never twice: words already streamed have been said.
        if not replies and result.speech and not said:
            replies.append(result.speech)

        understood = bool(result.actions or result.speech.strip())
        # The model's prose is where the hedging comes from, so this is the
        # reply the voice layer is really aimed at.
        spoken = voice.compose(" ".join(replies), language,
                               acted=bool(result.actions))
        return Turn(reply=spoken, understood=understood,
                    skill=result.actions[0].skill if result.actions else "",
                    via="llm", streamed=said, stream=reply if said else None)

    # -- streaming the model's reply ------------------------------------------

    def _stream_for(self, language: str) -> StreamedReply | None:
        """A reply to stream this turn into, or None to wait for the whole answer."""
        from .nlu.llm import brain

        if self.speaker is None or not brain.can_stream():
            return None
        # Silent mode still streams — into the HUD only.
        spoken = consent.allows(Capability.SPEAKER) and bool(self.cfg.assistant.speaks)
        return StreamedReply(language, spoken=spoken)

    def _interpret_streamed(self, text: str, language: str, reply: StreamedReply,
                            timer: TurnTimer, token: CancelToken):
        """`brain.interpret`, with its answer spoken as it is written.

        Three threads, each with one job: the model is read on its own thread;
        the reply is spoken on another, sentence by sentence; and the calling
        thread — the listen thread, for a voice turn — waits in `_await_brain`,
        still hearing the wake word, so the user can cut in as they could on
        an ordinary reply.
        """
        from .nlu.llm import BrainResult, brain

        context = self._live_context(text)
        outcome: dict[str, Any] = {}

        def work() -> None:
            result = None
            try:
                result = brain.interpret(text, language, context,
                                         on_event=reply.on_event, cancel=token)
                outcome["result"] = result
            except Cancelled:
                pass
            except Exception as exc:  # noqa: BLE001 - reported below, never lost
                log.exception("Streamed model call failed")
                outcome["error"] = exc
            finally:
                # Always, and before any tool runs: whatever is said next waits
                # for this reply's speech, and that speech ends only here. A
                # broken or refused stream keeps its held fragment to itself.
                reply.close(flush=result is not None
                            and not (result.error or result.refused))

        token.on_cancel(reply.cancel)
        self._streaming = reply
        if reply.spoken:
            reply.speech = self._speak_streamed(reply, language)

        started = time.monotonic()
        worker = threading.Thread(target=work, name="brain-stream", daemon=True)
        worker.start()
        self._await_brain(worker, token)
        token.check()

        full = time.monotonic() - started
        # What the user waited for is the first sentence, not the last.
        timer.mark("brain", reply.first_release_at - started
                   if reply.first_release.is_set() else full)
        # False when the model refused to stream and answered whole instead.
        timer.note(streamed=bool(reply.first_text_at), brain_full_ms=round(full * 1000))
        if reply.first_text_at:
            timer.note(ttft_ms=round((reply.first_text_at - started) * 1000))

        if "result" in outcome:
            return outcome["result"]
        failure = outcome.get("error")
        return BrainResult(
            error=f"{type(failure).__name__}: {failure}" if failure else "no answer",
            error_kind="network" if failure is not None
            and net.looks_like_connectivity(failure) else "other",
        )

    def _await_brain(self, worker: threading.Thread, token: CancelToken) -> None:
        """Wait for a streamed model call, still listening for the wake word.

        The reply starts playing while the model is writing it, and on a voice
        turn this is the listen thread — the only one allowed to read the
        microphone. Blocking here without reading would make barge-in deaf for
        exactly as long as the model takes to finish; so, while a reply is
        playing, the frames go to the wake-word detector as they would in the
        listen loop. A wake word calls the turn off and hands the microphone
        straight back to the loop (`_barge_in`).
        """
        capture = self.capture
        pump = (capture is not None and threading.current_thread() is self._thread
                and self.cfg.tts.barge_in and self._wake_available)
        frames = FrameAccumulator(getattr(self.wake, "frame_size", 1280))
        while worker.is_alive():
            if token.cancelled:
                # Cancelling closed the connection, which ends the read at
                # once; don't wait on a socket that somehow didn't notice.
                worker.join(1.0)
                return
            if not pump:
                worker.join(0.05)
                continue
            block = capture.poll(0.03)
            if block is None:
                continue
            if not self.player.is_playing or self.player.is_earcon:
                frames.reset()
                continue
            for frame in frames.push(block):
                if self.wake.triggered(frame):
                    log.info("Barge-in — stopping a reply still being written")
                    self._barge_in = True
                    self.cancel_current_turn("barge-in")
                    break

    def _speak_streamed(self, reply: StreamedReply, language: str) -> threading.Thread:
        """Say a streamed reply's sentences as they are released.

        Takes the speech lock at once, before there is anything to say, so
        whatever this turn says next — a confirmation prompt, a skill's reply —
        queues behind it instead of racing it for the speakers.
        """
        def run() -> None:
            with self._speak_lock:
                sentences = reply.sentences()
                first = next(sentences, None)
                if first is None:
                    return  # the model went straight to a tool, or was stopped
                bus.set_state(State.SPEAKING)
                try:
                    self.speaker.speak_stream(itertools.chain((first,), sentences), language)
                except Exception:  # noqa: BLE001 - the lock must still be released
                    log.exception("Speaking a streamed reply failed")
                if self.capture:
                    self.capture.drain()  # don't transcribe our own reply

        thread = threading.Thread(target=run, name="speak-stream", daemon=True)
        thread.start()
        return thread

    def _wait_for_streamed_speech(self, timeout: float = 60.0) -> None:
        """Let a streamed reply finish being said before anything else is.

        Its speaking thread may not have the speech lock yet, and a lock is
        not a queue: without this, a confirmation prompt could be read out
        before the sentence that led up to it — and then the microphone,
        listening for "yes", would hear that sentence instead.
        """
        reply = self._streaming
        speech = reply.speech if reply is not None else None
        if speech is not None and speech.is_alive() and speech is not threading.current_thread():
            speech.join(timeout)

    def _end_streamed_turn(self, reply: StreamedReply, timer: TurnTimer,
                           followup: bool = True) -> None:
        """A turn whose answer was spoken as it was written ends when the speaking does."""
        speech = reply.speech
        if speech is None:
            # Silent mode: shown, never said. The turn is over now.
            timer.done()
            bus.set_state(State.IDLE)
            if followup:
                self._open_followup()
            return

        if reply.first_release.is_set():
            threading.Thread(target=self._finish_turn,
                             args=(timer, reply.first_release_at),
                             name="turn-timing", daemon=True).start()
        else:
            timer.done()

        def run() -> None:
            speech.join()
            # Barge-in already moved us to LISTENING; don't stomp on it.
            if bus.state is State.SPEAKING:
                bus.set_state(State.IDLE)
            if followup:
                self._open_followup()

        threading.Thread(target=run, name="speak-end", daemon=True).start()

    def _resolve_language(self, transcript=None, detected: str = "", text: str = "") -> str:
        """Which language to reply in.

        Answering a Hindi question in English is the single most jarring thing
        a bilingual assistant can do, so this is deliberate rather than a
        one-line guess. `detect_language` owns the policy; the config can pin
        one language if you'd rather it never switch.
        """
        from .nlu.normalize import detect_language

        preference = self.cfg.assistant.default_reply_language
        if preference in ("hi", "en"):
            return preference

        if transcript is not None:
            return detect_language(
                transcript.text,
                whisper_language=transcript.language,
                whisper_probability=transcript.language_probability,
                previous=self.last_language,
            )
        return detect_language(text, whisper_language=detected, previous=self.last_language)

    def _live_context(self, text: str = "") -> dict[str, Any]:
        """Volatile facts for the LLM. Kept out of the cached system prompt.

        Includes what the user asked to be remembered — but only with the
        memory permission, and only the facts that share words with `text`, so
        a question about the weather does not carry family details along.
        """
        context: dict[str, Any] = {"time": time.strftime("%I:%M %p").lstrip("0")}
        recent = self.memory.describe()
        if recent:
            context["recent"] = recent
        if text and consent.allows(Capability.MEMORY):
            try:
                from .memory import memory as remembered

                facts = [fact.text for fact in remembered.relevant(text)]
            except Exception as exc:  # noqa: BLE001 - a bad store must not stop the turn
                log.warning("Could not read remembered facts: %s", exc)
                facts = []
            if facts:
                context["facts"] = facts
        window = winutil.foreground_window()
        if window.get("title"):
            context["foreground"] = window["title"][:80]
        try:
            import psutil

            battery = psutil.sensors_battery()
            if battery:
                context["battery"] = round(battery.percent)
        except Exception:  # noqa: BLE001
            pass
        return context

    # -- speaking -----------------------------------------------------------

    def speak(self, text: str, language: str = "en", via: str = "") -> bool:
        """Speak and block until done. Used where ordering matters."""
        if not text.strip() or self.speaker is None:
            return True
        # Silent mode and a revoked speaker permission end in the same place —
        # the reply still reaches the window, it just isn't read out. Publishing
        # it either way is what keeps silent mode usable rather than mute.
        if not consent.allows(Capability.SPEAKER) or not self.cfg.assistant.speaks:
            bus.publish(Event.REPLY, text=text, language=language,
                        spoken=False, via=via)
            return True
        self._wait_for_streamed_speech()
        with self._speak_lock:
            bus.set_state(State.SPEAKING)
            bus.publish(Event.REPLY, text=text, language=language, via=via)
            ok = self.speaker.speak(text, language)
            if self.capture:
                # Drop whatever the microphone picked up of our own voice.
                self.capture.drain()
            return ok

    def _finish_turn(self, timer: TurnTimer, started: float,
                     limit: float = 15.0) -> None:
        """Close the turn once the reply is actually audible.

        Polled rather than pushed because the speaker backends differ too much
        to share a callback: Edge synthesises a whole clip and hands it to the
        player, while SAPI owns its own audio path and never touches the
        player at all. Waiting on the player's own start timestamp is the one
        signal both can be asked about, and the poll costs a few milliseconds
        of a thread that would otherwise be idle.

        On the SAPI path no start is ever recorded, so this gives up at
        `limit` and logs the turn without a `tts` stage — a missing number
        being better than an invented one.

        The turn is logged as ending at that first sound even when this
        notices it late, as it does for a streamed reply that was already
        playing when the model finished writing it.
        """
        while time.monotonic() - started < limit:
            heard = self.player.last_started_at
            if heard > started:
                timer.mark("tts", heard - started)
                timer.done(ended_ago=max(0.0, time.monotonic() - heard))
                return
            if not self._running.is_set():
                break
            time.sleep(0.01)
        timer.done()

    def speak_async(self, text: str, language: str = "en", via: str = "",
                    timer: TurnTimer | None = None, followup: bool = True) -> None:
        """Speak without blocking the caller, returning to IDLE when finished.

        `followup=False` for a typed command: nobody is talking, so there is
        no reason to hold the microphone open afterwards.
        """
        if not text.strip() or self.speaker is None:
            if timer is not None:
                timer.done()
            bus.set_state(State.IDLE)
            if followup:
                self._open_followup()
            return

        def run() -> None:
            try:
                started = time.monotonic()
                if timer is not None:
                    # Hand the timer a deadline it can stop at without waiting
                    # for the whole reply to finish playing.
                    threading.Thread(
                        target=self._finish_turn, args=(timer, started),
                        name="turn-timing", daemon=True,
                    ).start()
                self.speak(text, language, via=via)
            finally:
                # Barge-in already moved us to LISTENING; don't stomp on it.
                if bus.state is State.SPEAKING:
                    bus.set_state(State.IDLE)
                if followup:
                    self._open_followup()

        threading.Thread(target=run, name="speak", daemon=True).start()

    def _on_announcement(self, en: str, hi: str, kind: str) -> None:
        """A timer fired or a reminder came due — say it unprompted."""
        language = self.last_language
        bus.publish(Event.LOG, message=f"announcement ({kind})", kind=kind)
        self.speak(hi if language.startswith("hi") and hi else en, language)
        bus.set_state(State.IDLE)

    # -- confirmation -------------------------------------------------------

    def _confirm_by_voice(self, prompt_en: str, prompt_hi: str, risk: Risk) -> bool:
        """Ask out loud, then take the first answer: a spoken yes, or a click.

        A voice turn runs on the listen thread, inside the skill call, so it
        borrows the microphone directly. A typed turn runs on a server thread;
        listening there raced the listen loop for the same capture queue and
        heard half the answer, and with the microphone closed it heard nothing
        and refused every time. So a typed turn's prompt is still spoken, but
        it waits only for the on-screen answer.
        """
        language = self.last_language
        prompt = prompt_hi if language.startswith("hi") and prompt_hi else prompt_en

        self._screen_answer = None
        self._screen_answered.clear()
        self._awaiting_confirmation = True
        bus.set_state(State.CONFIRMING, prompt=prompt, risk=risk.value)
        bus.publish(Event.CONFIRM_REQUEST, prompt=prompt, risk=risk.value)
        answer = ""
        try:
            self.speak(prompt, language)
            if self._may_listen_for_answer():
                answer = self._listen_briefly(self.cfg.permissions.confirm_timeout_sec)
            else:
                self._screen_answered.wait(_SCREEN_CONFIRM_SEC)
        finally:
            self._awaiting_confirmation = False

        if self._screen_answer is not None:
            approved, heard = self._screen_answer, "(on screen)"
        else:
            approved, heard = bool(answer) and is_affirmative(answer), answer
        bus.publish(Event.CONFIRM_RESULT, approved=approved, heard=heard or "")
        log.info("Confirmation heard %r -> %s", heard, "yes" if approved else "no")
        return approved

    def _may_listen_for_answer(self) -> bool:
        """Only the listen thread reads the microphone, and only for a voice turn."""
        return (self._turn_source == "voice" and self.capture is not None
                and threading.current_thread() is self._thread)

    def answer_confirmation(self, approved: bool) -> bool:
        """An answer given on screen. Ignored unless a question is open."""
        if not self._awaiting_confirmation:
            return False
        self._screen_answer = bool(approved)
        self._screen_answered.set()
        return True

    def _listen_briefly(self, timeout_sec: float) -> str:
        """Record one short answer. Returns '' on silence.

        Transcribed in `short_answer` mode, which matters more than it sounds:
        "haan", "ji" and "ok" are on the list of things Whisper hallucinates
        onto silence, so the ordinary filter threw away every spoken yes and
        the gate read it as a refusal.
        """
        if self.capture is None or self.transcriber is None:
            return ""

        self.capture.drain()
        segmenter = SpeechSegmenter(
            self.vad,
            sample_rate=self.cfg.audio.sample_rate,
            threshold=self.cfg.vad.threshold,
            silence_ms=500,       # answers are one word; end them quickly
            patience_silence_ms=700,
            min_speech_ms=150,
            max_utterance_sec=4,
            no_speech_timeout_sec=timeout_sec,
        )
        segmenter.reset()
        frames = FrameAccumulator(self.vad.frame_size)
        deadline = time.monotonic() + timeout_sec + 5

        for block in self.capture.blocks(timeout=0.3):
            if time.monotonic() > deadline or self._screen_answered.is_set():
                break
            for frame in frames.push(block):
                result = segmenter.push(frame)
                if result in (SegmentResult.WAITING, SegmentResult.SPEAKING):
                    continue
                if result in (SegmentResult.COMPLETE, SegmentResult.TIMEOUT):
                    try:
                        return self._hear_answer(segmenter.audio)
                    except Exception as exc:  # noqa: BLE001
                        log.error("Confirmation transcription failed: %s", exc)
                        return ""
                return ""  # silence or a blip — treat as no
        return ""

    def _hear_answer(self, audio: np.ndarray) -> str:
        """A yes or a no — decoded once when once is enough.

        The fast model reads "haan" and "yes" perfectly well, yet in real logs
        the slow pass ran on almost every confirmation, because the decoder's
        confidence on real speech sat far below the escalation threshold. Only
        an answer that is neither a clear yes nor a clear no now gets the
        second opinion.
        """
        first = self._transcribe_fast(audio, short_answer=True)
        if is_affirmative(first.text) or is_negative(first.text):
            return first.text
        return self._second_pass(audio, first, short_answer=True).text

    def _transcribe_routed(self, audio: np.ndarray, hint: str | None) -> tuple[Any, bool]:
        """Both passes as before — unless the fast one already settled it.

        Returns the transcript and whether the fast pass was accepted on its
        own. A command the rules recognise for a skill with only closed
        parameters (or an app name the index is certain of) gains nothing from
        the slow model, which in real logs cost five to nine seconds a
        command. See `stt/policy.py` for the evidence and the exact rule.
        """
        from .stt.policy import fast_pass_is_enough

        if not callable(getattr(self.transcriber, "second_pass", None)):
            return self.transcriber.transcribe(
                audio, self.cfg.audio.sample_rate, hint=hint), False

        first = self._transcribe_fast(audio, hint=hint)
        if self.cfg.stt.escalation == "route" and first.text.strip():
            intent = route(first.text, threshold=float(self.cfg.brain.rules_threshold))
            if fast_pass_is_enough(intent):
                log.info("Fast pass accepted for %s — no second opinion needed", intent.skill)
                return first, True
        return self._second_pass(audio, first, hint=hint), False

    def _transcribe_fast(self, audio: np.ndarray, *, hint: str | None = None,
                         short_answer: bool = False):
        """The fast pass alone where there are two; the only pass otherwise."""
        rate = self.cfg.audio.sample_rate
        if callable(getattr(self.transcriber, "second_pass", None)):
            return self.transcriber.transcribe(audio, rate, hint=hint,
                                               short_answer=short_answer, escalate=False)
        return self.transcriber.transcribe(audio, rate, hint=hint, short_answer=short_answer)

    def _second_pass(self, audio: np.ndarray, first, *, hint: str | None = None,
                     short_answer: bool = False):
        """What `transcribe` would have returned, after a deferred decision."""
        second = getattr(self.transcriber, "second_pass", None)
        if not callable(second):
            return first
        return second(audio, first, self.cfg.audio.sample_rate,
                      short_answer=short_answer, hint=hint)

    @staticmethod
    def _confirm_headless(prompt_en: str, prompt_hi: str, risk: Risk) -> bool:
        """Text-mode confirmation, for `--text` and scripted runs."""
        try:
            answer = input(f"\n  {prompt_en} [y/N] ").strip()
        except (EOFError, KeyboardInterrupt):
            return False
        return is_affirmative(answer)


orchestrator = Orchestrator()
