/**
 * The live connection to the engine.
 *
 * One WebSocket, one reconnect loop, one event reducer — shared by the HUD and
 * by the microphone check, because both want the same two things: what state the
 * engine is in, and how loud the room is.
 *
 * The token rides in the subprotocol list rather than a query string. A browser
 * WebSocket cannot set an Authorization header, and a query string ends up in
 * logs and referrers.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { jarvis, type EngineInfo } from "./bridge";

export type EngineState =
  | "starting"
  | "idle"
  | "listening"
  | "thinking"
  | "acting"
  | "speaking"
  | "confirming"
  | "error";

export interface Turn {
  id: number;
  kind: "you" | "jarvis" | "action" | "error" | "confirm";
  text: string;
  meta?: string;
  /** True when a re-decode replaced the words for this same utterance. */
  corrected?: boolean;
  /** A confirmation still waiting for its answer — shown with Yes/No buttons. */
  pending?: boolean;
  /**
   * Set on a reply the model streamed: its sentences arrive one by one under
   * this id, and the final `reply` with the same id replaces them whole.
   */
  replyId?: string;
  /**
   * How this turn was resolved: "rule"/"example" offline, "llm" if a model was
   * asked, "local" for the engine's own canned words. Shown as a badge, so the
   * split between free local work and paid calls is visible per turn instead of
   * being something the documentation asserts.
   */
  via?: string;
}

export interface MicHealth {
  open: boolean;
  reason: string | null;
  recent_peak: number;
  too_quiet: boolean;
  wake_word: boolean;
}

export interface EngineStatus {
  microphone?: MicHealth;
  session?: { account: string };
  llm?: { provider: string; label: string; model: string; has_key: boolean };
  speech?: { provider: string; label: string; has_key: boolean };
  skills?: number;
}

/** Stage-by-stage latency for one finished turn, newest last. */
export type Timing = {
  totalMs: number;
  stages: Record<string, number>;
  via: string;
  skill: string;
};

const RECONNECT_MS = 1500;
const LEVEL_DECAY_MS = 400;
const MAX_TURNS = 200;

export function useEngine() {
  const [info, setInfo] = useState<EngineInfo | null>(null);
  const [connected, setConnected] = useState(false);
  const [state, setState] = useState<EngineState>("starting");
  const [followUp, setFollowUp] = useState(false);
  const [level, setLevel] = useState(0);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [status, setStatus] = useState<EngineStatus>({});
  const [needsKey, setNeedsKey] = useState(false);
  const [timing, setTiming] = useState<Timing | null>(null);
  /** The window a picture of which is on its way to the model, while it is. */
  const [screenShare, setScreenShare] = useState<string | null>(null);

  const socket = useRef<WebSocket | null>(null);
  const retryTimer = useRef<number | undefined>(undefined);
  const decayTimer = useRef<number | undefined>(undefined);
  const nextId = useRef(1);

  const addTurn = useCallback((turn: Omit<Turn, "id">) => {
    setTurns((prev) => {
      const next = [...prev, { ...turn, id: nextId.current++ }];
      return next.length > MAX_TURNS ? next.slice(-MAX_TURNS) : next;
    });
  }, []);

  /** GET /status — the microphone diagnosis, the account, the chosen model. */
  const refreshStatus = useCallback(async (current: EngineInfo) => {
    try {
      const response = await fetch(`${current.url}/status`, {
        headers: { authorization: `Bearer ${current.token}` },
      });
      if (response.ok) setStatus((await response.json()) as EngineStatus);
    } catch {
      /* the reconnect loop comes back around */
    }
  }, []);

  useEffect(() => {
    void jarvis.info().then(setInfo);
  }, []);

  useEffect(() => {
    if (!info) return;
    let disposed = false;
    let statusTimer: ReturnType<typeof setTimeout> | null = null;

    /**
     * Re-read /status shortly after a state change, coalescing the burst.
     *
     * There is a race at startup: the socket opens, the session unlocks and
     * the microphone opens inside the same second. The status read on connect
     * can therefore catch the microphone still shut and leave "Microphone
     * closed — audio disabled" on screen while the engine is plainly
     * listening — alarming, and wrong. Re-reading on the next state change
     * corrects it.
     */
    const scheduleStatusRefresh = () => {
      if (statusTimer) return;
      statusTimer = setTimeout(() => {
        statusTimer = null;
        if (!disposed) void refreshStatus(info);
      }, 800);
    };

    const handle = (event: Record<string, unknown>) => {
      switch (event.type) {
        case "state":
          setState(event.state as EngineState);
          setFollowUp(Boolean(event.follow_up));
          scheduleStatusRefresh();
          break;

        case "level": {
          setLevel(Number(event.level ?? 0));
          // Decay to silence if the stream stops, so the ring cannot freeze
          // mid-pulse and imply we are still listening.
          window.clearTimeout(decayTimer.current);
          decayTimer.current = window.setTimeout(() => setLevel(0), LEVEL_DECAY_MS);
          break;
        }

        case "timing":
          // What the last turn cost, broken down. The engine measures it; the
          // HUD is the only place a person can actually see it without
          // reading a log file.
          setTiming({
            totalMs: Number(event.total_ms ?? 0),
            stages: (event.stages_ms ?? {}) as Record<string, number>,
            via: String(event.via ?? ""),
            skill: String(event.skill ?? ""),
          });
          break;

        case "transcript":
          setTurns((prev) => {
            // A re-decode replaces the words of the same utterance rather than
            // adding a second bubble. The user said it once.
            const last = prev[prev.length - 1];
            if (event.corrected && last && last.kind === "you") {
              return [
                ...prev.slice(0, -1),
                { ...last, text: String(event.text ?? ""), corrected: true },
              ];
            }
            const next = [
              ...prev,
              {
                id: nextId.current++,
                kind: "you" as const,
                text: String(event.text ?? ""),
                meta: String(event.language ?? ""),
              },
            ];
            return next.length > MAX_TURNS ? next.slice(-MAX_TURNS) : next;
          });
          void refreshStatus(info);
          break;

        case "reply_delta":
        case "reply": {
          const text = String(event.text ?? "");
          const replyId = event.reply_id ? String(event.reply_id) : "";
          if (!replyId) {
            addTurn({ kind: "jarvis", text, via: String(event.via ?? "") });
            break;
          }
          // A streamed reply grows one bubble: each sentence is appended as it
          // is released, and the final `reply` settles the bubble's text.
          setTurns((prev) => {
            const at = prev.findIndex((turn) => turn.replyId === replyId);
            if (at < 0) {
              const next = [
                ...prev,
                { id: nextId.current++, kind: "jarvis" as const, text, via: "llm", replyId },
              ];
              return next.length > MAX_TURNS ? next.slice(-MAX_TURNS) : next;
            }
            const turn = prev[at];
            const grown = event.type === "reply" ? text : `${turn.text} ${text}`.trim();
            return [...prev.slice(0, at), { ...turn, text: grown }, ...prev.slice(at + 1)];
          });
          break;
        }

        case "action":
          addTurn({
            kind: "action",
            text: `${String(event.skill)}(${formatArgs(event.args)})`,
            via: String(event.via ?? ""),
          });
          break;

        case "confirm_request":
          addTurn({ kind: "confirm", text: String(event.prompt ?? ""), pending: true });
          break;

        case "confirm_result":
          // The question is settled, by voice or by click: retire its buttons.
          setTurns((prev) =>
            prev.map((turn) => (turn.pending ? { ...turn, pending: false } : turn))
          );
          addTurn({ kind: "confirm", text: event.approved ? "Approved." : "Cancelled." });
          break;

        case "needs_key":
          setNeedsKey(true);
          break;

        case "screen_share":
          // Shown for exactly as long as the request runs — the user should
          // never have to wonder whether their screen is being looked at.
          setScreenShare(event.active ? String(event.target ?? "your screen") : null);
          break;

        case "error":
          addTurn({ kind: "error", text: String(event.message ?? "unknown error") });
          void refreshStatus(info);
          break;

        default:
          break;
      }
    };

    const connect = () => {
      if (disposed) return;
      let ws: WebSocket;
      try {
        ws = new WebSocket(info.ws, ["jarvis.bearer", info.token]);
      } catch {
        retryTimer.current = window.setTimeout(connect, RECONNECT_MS);
        return;
      }
      socket.current = ws;

      ws.onopen = () => {
        setConnected(true);
        void refreshStatus(info);
      };
      ws.onclose = () => {
        setConnected(false);
        if (!disposed) retryTimer.current = window.setTimeout(connect, RECONNECT_MS);
      };
      ws.onerror = () => ws.close();
      ws.onmessage = (message) => {
        try {
          handle(JSON.parse(String(message.data)) as Record<string, unknown>);
        } catch {
          /* a malformed frame is not worth tearing the socket down for */
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      if (statusTimer) clearTimeout(statusTimer);
      window.clearTimeout(retryTimer.current);
      window.clearTimeout(decayTimer.current);
      socket.current?.close();
      socket.current = null;
    };
  }, [info, addTurn, refreshStatus]);

  // Engine lifecycle messages arrive from the main process, not the socket.
  useEffect(() => {
    const offStatus = jarvis.onStatus((payload) => {
      if ((payload as { state?: string })?.state === "failed") setState("error");
    });
    const offError = jarvis.onError((message) => addTurn({ kind: "error", text: message }));
    return () => {
      offStatus();
      offError();
    };
  }, [addTurn]);

  const send = useCallback(
    async (text: string) => {
      const value = text.trim();
      if (!info || !value) return;
      addTurn({ kind: "you", text: value });
      try {
        const response = await fetch(`${info.url}/command`, {
          method: "POST",
          headers: {
            authorization: `Bearer ${info.token}`,
            "content-type": "application/json",
          },
          body: JSON.stringify({ text: value }),
        });
        if (!response.ok) {
          const body = (await response.json().catch(() => ({}))) as { error?: string };
          addTurn({ kind: "error", text: body.error ?? `Engine said ${response.status}.` });
        }
      } catch (err) {
        addTurn({ kind: "error", text: `Engine unreachable: ${(err as Error).message}` });
      }
    },
    [info, addTurn]
  );

  const refresh = useCallback(() => {
    if (info) void refreshStatus(info);
  }, [info, refreshStatus]);

  /**
   * Answers the open confirmation with a click. A typed command used to be
   * confirmable only out loud, which with the microphone closed meant every
   * gated command was refused.
   */
  const answerConfirmation = useCallback((approved: boolean) => {
    const ws = socket.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "confirm_answer", approved }));
    }
  }, []);

  return {
    info,
    connected,
    state,
    followUp,
    level,
    turns,
    status,
    needsKey,
    timing,
    screenShare,
    clearNeedsKey: useCallback(() => setNeedsKey(false), []),
    send,
    refresh,
    answerConfirmation,
  };
}

export function formatArgs(args: unknown): string {
  if (!args || typeof args !== "object") return "";
  return Object.entries(args as Record<string, unknown>)
    .map(([key, value]) => `${key}=${JSON.stringify(value)}`)
    .join(", ");
}
