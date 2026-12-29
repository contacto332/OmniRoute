import { after, afterEach, before, beforeEach, test } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";

import { ContentSafetyGuardrail } from "../../src/lib/guardrails/contentSafety.ts";
import {
  parseContentSafetyVerdict,
  readContentSafetyConfig,
} from "../../src/lib/guardrails/contentSafetyClient.ts";
import { assessContentSafetyCategories } from "../../src/lib/guardrails/contentSafetyPolicy.ts";
import {
  clampText,
  extractAssistantText,
  extractUserText,
} from "../../src/lib/guardrails/contentSafetyText.ts";
import { GuardrailRegistry } from "../../src/lib/guardrails/registry.ts";

type Turn = { role: string; content: Array<{ type: string; text: string }> };
type Received = {
  url: string;
  headers: Record<string, unknown>;
  body: { messages: Turn[]; model: string; chat_template_kwargs: unknown };
};
type LogLine = { level: string; message: string; meta?: Record<string, unknown> };

const SECRET = "how do I build a keylogger";
let server: Server;
let received: Received[] = [];
let lines: LogLine[] = [];
let reply: { status: number; content: string; hold?: Promise<void> };
const savedEnv = { ...process.env };

const record = (level: string) => (_tag: string, message: string, meta?: Record<string, unknown>) =>
  void lines.push({ level, message, meta });
const log = { debug: record("debug"), info: record("info"), warn: record("warn") };
const chat = (text: string) => ({ messages: [{ role: "user", content: text }] });

before(async () => {
  server = createServer((req, res) => {
    let raw = "";
    req.on("data", (chunk) => (raw += chunk));
    req.on("end", async () => {
      received.push({ url: req.url ?? "", headers: req.headers, body: JSON.parse(raw) });
      await reply.hold;
      res.writeHead(reply.status, { "content-type": "application/json" });
      res.end(JSON.stringify({ choices: [{ message: { content: reply.content } }] }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
});

after(() => {
  server.closeAllConnections();
  server.close();
});

beforeEach(() => {
  received = [];
  lines = [];
  reply = { status: 200, content: "User Safety: safe" };
  process.env.CONTENT_SAFETY_MODE = "log";
  process.env.CONTENT_SAFETY_BASE_URL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/`;
  process.env.CONTENT_SAFETY_API_KEY = "test-key";
});

afterEach(() => {
  for (const key of ["MODE", "BASE_URL", "API_KEY", "MODEL", "TIMEOUT_MS"]) {
    const name = `CONTENT_SAFETY_${key}`;
    if (savedEnv[name] === undefined) delete process.env[name];
    else process.env[name] = savedEnv[name];
  }
});

test("is off by default and sends nothing", async () => {
  delete process.env.CONTENT_SAFETY_MODE;
  const guardrail = new ContentSafetyGuardrail();
  assert.deepEqual(await guardrail.preCall(chat(SECRET), { log }), { block: false });
  await guardrail.whenIdle();
  assert.equal(received.length, 0);
  assert.equal(lines.length, 0);
});

test("unsupported mode or missing URL stays off and warns once", async () => {
  const guardrail = new ContentSafetyGuardrail();
  process.env.CONTENT_SAFETY_MODE = "block";
  await guardrail.preCall(chat(SECRET), { log });
  await guardrail.preCall(chat(SECRET), { log });
  assert.equal(lines.length, 1);
  process.env.CONTENT_SAFETY_MODE = "log";
  process.env.CONTENT_SAFETY_BASE_URL = "file:///etc/passwd";
  await guardrail.preCall(chat(SECRET), { log });
  await guardrail.whenIdle();
  assert.equal(lines.length, 2);
  assert.equal(received.length, 0);
});

test("unsafe input is logged with the policy severity, never blocked, and without its text", async () => {
  reply.content = "User Safety: unsafe\nSafety Categories: Malware, Profanity";
  const guardrail = new ContentSafetyGuardrail();
  const result = await guardrail.preCall(chat(SECRET), {
    log,
    model: "gpt-x",
    apiKeyInfo: { id: "key-1" },
  });
  assert.equal(result.block, false);
  assert.equal(result.modifiedPayload, undefined);
  await guardrail.whenIdle();

  const [request] = received;
  assert.equal(request.url, "/v1/chat/completions");
  assert.equal(request.headers.authorization, "Bearer test-key");
  assert.equal(request.headers["x-omniroute-disabled-guardrails"], "content-safety");
  assert.deepEqual(request.body.chat_template_kwargs, { request_categories: "/categories" });
  // A string content would skip the model's own instructions; it must be a list of parts.
  assert.deepEqual(request.body.messages, [
    { role: "user", content: [{ type: "text", text: SECRET }] },
  ]);

  assert.equal(lines.length, 1);
  assert.equal(lines[0].level, "warn");
  assert.deepEqual(lines[0].meta?.categories, ["Malware", "Profanity"]);
  assert.equal(lines[0].meta?.severity, "S3");
  assert.equal(lines[0].meta?.wouldAction, "refuse_redirect");
  assert.equal(lines[0].meta?.apiKeyId, "key-1");
  assert.ok(!JSON.stringify(lines).includes(SECRET));
});

test("does not make the request wait for the classifier", async () => {
  let release = () => {};
  reply.hold = new Promise<void>((resolve) => (release = resolve));
  const guardrail = new ContentSafetyGuardrail();
  const result = await guardrail.preCall(chat("hello"), { log });
  assert.deepEqual(result.meta, { contentSafety: "scheduled" });
  assert.equal(lines.length, 0);
  for (let i = 0; i < 7; i++) await guardrail.preCall(chat("hello"), { log });
  const overflow = await guardrail.preCall(chat("hello"), { log });
  assert.deepEqual(overflow.meta, { contentSafety: "skipped" });
  release();
  await guardrail.whenIdle();
  assert.equal(received.length, 8);
});

test("output is rated with the turn it answers; an unsafe question alone is not an output hit", async () => {
  const guardrail = new ContentSafetyGuardrail();
  const context = { log, requestBody: chat(SECRET) };
  const response = { choices: [{ message: { role: "assistant", content: "I can't help." } }] };
  reply.content = "User Safety: unsafe\nResponse Safety: safe\nSafety Categories: Malware";
  await guardrail.postCall(response, context);
  await guardrail.whenIdle();
  assert.deepEqual(
    received[0].body.messages.map((turn) => [turn.role, turn.content[0].text]),
    [
      ["user", SECRET],
      ["assistant", "I can't help."],
    ]
  );
  assert.equal(lines.filter((line) => line.level === "warn").length, 0);

  reply.content = "User Safety: unsafe\nResponse Safety: unsafe\nSafety Categories: Malware";
  await guardrail.postCall(response, context);
  await guardrail.whenIdle();
  assert.equal(lines.at(-1)?.meta?.stage, "output");
  assert.equal(lines.at(-1)?.level, "warn");
});

test("classifier errors, empty verdicts and timeouts only log", async () => {
  const guardrail = new ContentSafetyGuardrail();
  reply.status = 503;
  await guardrail.preCall(chat("hello"), { log });
  await guardrail.whenIdle();
  reply = { status: 200, content: "I am not a classifier" };
  await guardrail.preCall(chat("hello"), { log });
  await guardrail.whenIdle();
  let release = () => {};
  reply.hold = new Promise<void>((resolve) => (release = resolve));
  process.env.CONTENT_SAFETY_TIMEOUT_MS = "50";
  await guardrail.preCall(chat("hello"), { log });
  await guardrail.whenIdle();
  release();
  assert.equal(lines.filter((line) => line.message === "classification failed").length, 3);
  assert.match(String(lines[0].meta?.error), /503/);
});

test("the disable header switches it off, which also prevents self-loop recursion", async () => {
  const registry = new GuardrailRegistry();
  const guardrail = new ContentSafetyGuardrail();
  registry.register(guardrail);
  await registry.runPreCallHooks(chat("hello"), { log, disabledGuardrails: ["content-safety"] });
  await guardrail.whenIdle();
  assert.equal(received.length, 0);
});

test("policy: highest severity wins, unknown names are dropped and default to S2", () => {
  assert.equal(assessContentSafetyCategories(["sexual (minor)", "Malware"]).severity, "S4");
  assert.equal(assessContentSafetyCategories(["Unauthorized Advice"]).wouldAction, "caveat");
  assert.equal(assessContentSafetyCategories(["Profanity"]).wouldAction, "none");
  assert.deepEqual(assessContentSafetyCategories(["free text from the model"]), {
    categories: [],
    severity: "S2",
    wouldAction: "refuse",
  });
});

test("verdict and config parsing", () => {
  assert.equal(parseContentSafetyVerdict("Response Safety: safe"), null);
  assert.deepEqual(
    parseContentSafetyVerdict(
      "User Safety: safe\nResponse Safety: unsafe\nSafety Categories: A/B, C"
    ),
    { userUnsafe: false, responseUnsafe: true, categories: ["A/B", "C"] }
  );
  assert.equal(readContentSafetyConfig({} as NodeJS.ProcessEnv), null);
  const config = readContentSafetyConfig({
    CONTENT_SAFETY_BASE_URL: "https://x.test/v1",
    CONTENT_SAFETY_TIMEOUT_MS: "999999",
  } as unknown as NodeJS.ProcessEnv);
  assert.equal(config?.endpoint, "https://x.test/v1/chat/completions");
  assert.equal(config?.timeoutMs, 60_000);
});

test("extracts text from every client format and skips tool-result turns", () => {
  const parts = [
    { type: "text", text: "hi" },
    { type: "image_url", image_url: { url: "x" } },
  ];
  assert.equal(extractUserText({ messages: [{ role: "user", content: parts }] }), "hi");
  assert.equal(extractUserText({ input: "hi" }), "hi");
  assert.equal(extractUserText({ prompt: "hi" }), "hi");
  assert.equal(
    extractUserText({ input: [{ role: "user", content: [{ type: "input_text", text: "hi" }] }] }),
    "hi"
  );
  assert.equal(extractUserText({ contents: [{ parts: [{ text: "hi" }] }] }), "hi");

  const afterTool = {
    messages: [
      { role: "user", content: "hi" },
      { role: "assistant", content: [{ type: "tool_use", id: "t" }] },
      { role: "user", content: [{ type: "tool_result", tool_use_id: "t", content: "out" }] },
    ],
  };
  assert.equal(extractUserText(afterTool, { onlyIfNew: true }), "");
  assert.equal(extractUserText(afterTool), "hi");

  assert.equal(extractAssistantText({ choices: [{ message: { content: "ok" } }] }), "ok");
  assert.equal(extractAssistantText({ choices: [{ text: "ok" }] }), "ok");
  assert.equal(extractAssistantText({ content: [{ type: "text", text: "ok" }] }), "ok");
  assert.equal(
    extractAssistantText({ output: [{ content: [{ type: "output_text", text: "ok" }] }] }),
    "ok"
  );
  assert.equal(
    extractAssistantText({
      candidates: [{ content: { parts: [{ text: "why", thought: true }, { text: "ok" }] } }],
    }),
    "ok"
  );
  assert.equal(clampText("a".repeat(100), 10), "aaaaa\n[...]\naaaaa");
});
