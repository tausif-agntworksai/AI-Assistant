"""Text to speech backends."""

from __future__ import annotations

import logging

from .base import NullSpeaker, Speaker, chunk_text

log = logging.getLogger(__name__)

__all__ = ["Speaker", "NullSpeaker", "chunk_text", "create_speaker"]


def create_speaker(cfg=None, player=None) -> Speaker:
    """Build the configured speaker, degrading rather than failing.

    Order matters: Edge needs the network, SAPI is offline but English-only,
    and NullSpeaker keeps the assistant usable (silently) if both fail.
    """
    if cfg is None:
        from ..config import settings

        cfg = settings.tts

    if cfg.backend == "none":
        return NullSpeaker()

    if cfg.backend == "edge":
        try:
            from .edge import EdgeSpeaker

            return EdgeSpeaker(
                voice_hi=cfg.voice_hi,
                voice_en=cfg.voice_en,
                rate=cfg.rate,
                volume=cfg.volume,
                pitch=getattr(cfg, "pitch", "+0Hz"),
                player=player,
                # Edge is chosen here once, but it can fail on any reply —
                # offline, or refused by Microsoft's endpoint. The Windows
                # voice speaks those replies instead of leaving them silent.
                fallback=_windows_voice(),
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Edge TTS unavailable (%s) - falling back to Windows SAPI", exc)

    voice = _windows_voice()
    if voice is not None:
        return voice
    log.error("No speech output available - running silently")
    return NullSpeaker()


def _windows_voice() -> Speaker | None:
    """The offline Windows voice, or None where there is no SAPI."""
    try:
        from .sapi import SapiSpeaker

        return SapiSpeaker()
    except Exception as exc:  # noqa: BLE001
        log.debug("Windows SAPI voice unavailable: %s", exc)
        return None
