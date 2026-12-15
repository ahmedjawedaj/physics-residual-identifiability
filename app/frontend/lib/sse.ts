/** Minimal server-sent-event parsing and a POST stream client. Pure parsing is split out so it can be tested. */
export type SseMessage = { event: string; data: unknown; id?: number };

/** Parse a text buffer into complete messages. The unfinished tail is returned so the caller can prepend it to the next chunk. */
export function parseSse(buffer: string): { messages: SseMessage[]; rest: string } {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const rest = blocks.pop() ?? "";
  const messages: SseMessage[] = [];
  for (const block of blocks) {
    let event = "message", id: number | undefined;
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (!line || line.startsWith(":")) continue; // comment or heartbeat
      const i = line.indexOf(":");
      const field = i < 0 ? line : line.slice(0, i), value = i < 0 ? "" : line.slice(i + 1).replace(/^ /, "");
      if (field === "event") event = value;
      else if (field === "data") data.push(value);
      else if (field === "id" && /^\d+$/.test(value)) id = Number(value);
    }
    if (!data.length) continue;
    let parsed: unknown = data.join("\n");
    try { parsed = JSON.parse(parsed as string); } catch { /* keep the raw text */ }
    messages.push({ event, data: parsed, id });
  }
  return { messages, rest };
}

export type StreamHandlers = { onMessage: (m: SseMessage) => void; signal?: AbortSignal };

/** POST a JSON body and feed every parsed event to the handler. Resolves when the stream ends. */
export async function postStream(url: string, body: unknown, h: StreamHandlers): Promise<void> {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), cache: "no-store", signal: h.signal });
  if (!response.ok || !response.body) {
    let detail = "";
    try { const j = await response.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j); } catch { /* no body */ }
    throw new Error(`API ${response.status}${detail ? `: ${detail}` : ""}`);
  }
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (value) buffer += decoder.decode(value, { stream: !done });
    const { messages, rest } = parseSse(buffer);
    buffer = rest;
    messages.forEach(h.onMessage);
    if (done) break;
  }
  const tail = parseSse(buffer + "\n\n");
  tail.messages.forEach(h.onMessage);
}
