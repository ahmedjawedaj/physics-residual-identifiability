"use client";
import { useEffect, useRef, useState } from "react";
import { getHealth } from "./api";

export type ApiState = { status: "checking" | "online" | "degraded" | "offline"; detail: string; models: number };

/** Polls /api/health. Slow while the API is up, fast while it is down. Calls onRecovered when it comes back after an outage. */
export function useApiHealth(onRecovered: () => void, fastMs = 3000, slowMs = 15000): ApiState {
  const [state, setState] = useState<ApiState>({ status: "checking", detail: "", models: 0 });
  const was = useRef<ApiState["status"]>("checking");
  const cb = useRef(onRecovered);
  cb.current = onRecovered;
  useEffect(() => {
    let alive = true, timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      const ctl = new AbortController(), abort = setTimeout(() => ctl.abort(), 4000);
      let next: ApiState;
      try {
        const h = await getHealth(ctl.signal);
        next = h.status === "ok" ? { status: "online", detail: `${h.models_available} checkpoints`, models: h.models_available }
          : { status: "degraded", detail: h.problems.join("; ") || "degraded", models: h.models_available };
      } catch (e) {
        next = { status: "offline", detail: e instanceof Error ? e.message : String(e), models: 0 };
      } finally { clearTimeout(abort); }
      if (!alive) return;
      const before = was.current;
      was.current = next.status;
      setState(old => (old.status === next.status && old.detail === next.detail ? old : next));
      if (next.status !== "offline" && before === "offline") cb.current();
      timer = setTimeout(tick, next.status === "offline" ? fastMs : slowMs);
    };
    tick();
    return () => { alive = false; clearTimeout(timer); };
  }, [fastMs, slowMs]);
  return state;
}
