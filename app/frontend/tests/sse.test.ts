import test from "node:test";
import assert from "node:assert/strict";
import { parseSse } from "../lib/sse.ts";

test("parses events, ids and JSON payloads", () => {
  const { messages, rest } = parseSse('id: 3\nevent: progress\ndata: {"stage":"load","sequence":3}\n\nevent: done\ndata: {"ok":true}\n\n');
  assert.equal(rest, "");
  assert.deepEqual(messages.map(m => m.event), ["progress", "done"]);
  assert.equal(messages[0].id, 3);
  assert.deepEqual(messages[0].data, { stage: "load", sequence: 3 });
});

test("keeps an unfinished tail for the next chunk and ignores heartbeats", () => {
  const first = parseSse(": keep-alive\n\nevent: progress\ndata: {\"a\":1}\n\nevent: progr");
  assert.equal(first.messages.length, 1);
  assert.equal(first.rest, "event: progr");
  const second = parseSse(first.rest + 'ess\ndata: {"a":2}\n\n');
  assert.deepEqual(second.messages[0].data, { a: 2 });
});

test("handles CRLF, multi-line data and non-JSON text", () => {
  const { messages } = parseSse("event: note\r\ndata: line one\r\ndata: line two\r\n\r\n");
  assert.equal(messages[0].data, "line one\nline two");
});

test("a block without data is dropped and a non-numeric id is ignored", () => {
  const { messages } = parseSse("event: x\n\nid: abc\nevent: y\ndata: 1\n\n");
  assert.equal(messages.length, 1);
  assert.equal(messages[0].id, undefined);
  assert.equal(messages[0].data, 1);
});
