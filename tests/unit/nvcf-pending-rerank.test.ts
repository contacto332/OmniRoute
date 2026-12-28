import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const TEST_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-nvcf-"));
process.env.DATA_DIR = TEST_DATA_DIR;

const core = await import("../../src/lib/db/core.ts");
const { handleRerank } = await import("../../open-sse/handlers/rerank.ts");
const { awaitNvcfResult } = await import("../../open-sse/utils/nvcfPending.ts");

const originalFetch = globalThis.fetch;
const STATUS_URL = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/status/";

test.afterEach(() => {
  globalThis.fetch = originalFetch;
});

test.after(async () => {
  // Let the fire-and-forget call-log writes settle before closing the DB handle.
  await new Promise((resolve) => setTimeout(resolve, 50));
  core.resetDbInstance();
  fs.rmSync(TEST_DATA_DIR, { recursive: true, force: true });
});

function pending(requestId: string | null = "req-1"): Response {
  return new Response(null, {
    status: 202,
    headers: requestId === null ? {} : { "NVCF-REQID": requestId },
  });
}

/** Serves `responses` in order (the last one repeats) and records every call. */
function stubFetch(responses: Array<() => Response>) {
  const calls: Array<{ url: string; init?: RequestInit }> = [];
  globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
    calls.push({ url: String(url), init });
    return responses[Math.min(calls.length, responses.length) - 1]();
  }) as typeof fetch;
  return calls;
}

function rerank() {
  return handleRerank({
    model: "nvidia/llama-nemotron-rerank-1b-v2",
    query: "q",
    documents: ["a", "b"],
    credentials: { apiKey: "test-key" },
  }) as Promise<Response>;
}

test("a 202 from NVIDIA is polled until the ranking is ready", async () => {
  const calls = stubFetch([
    () => pending(),
    () => pending(),
    () => Response.json({ rankings: [{ index: 1, logit: 3 }] }),
  ]);
  const response = await rerank();
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.deepEqual(body.results, [{ index: 1, relevance_score: 3, document: { text: "b" } }]);
  assert.equal(calls.length, 3);
  for (const call of calls.slice(1)) {
    assert.equal(call.url, `${STATUS_URL}req-1`);
    assert.equal(call.init?.method, "GET");
    assert.equal(new Headers(call.init?.headers).get("authorization"), "Bearer test-key");
  }
});

test("an upstream error while polling keeps its status", async () => {
  stubFetch([() => pending(), () => Response.json({ message: "slow down" }, { status: 429 })]);
  const response = await rerank();
  assert.equal(response.status, 429);
});

test("a 202 without a usable request id is a retryable 504, never an empty success", async () => {
  for (const id of [null, "../../other"]) {
    const calls = stubFetch([() => pending(id)]);
    const response = await rerank();
    assert.equal(response.status, 504);
    assert.equal(calls.length, 1);
  }
});

test("a request that stays pending ends in 504 at the deadline", async () => {
  stubFetch([() => pending()]);
  const result = await awaitNvcfResult(pending(), {}, { timeoutMs: 40, intervalMs: 5 });
  assert.equal(result.status, 504);
});

test("a status call that hangs is aborted at the deadline", async () => {
  globalThis.fetch = ((_url: unknown, init?: RequestInit) =>
    new Promise((_resolve, reject) => {
      // Keep the loop alive: AbortSignal.timeout uses an unref'd timer.
      const keepAlive = setTimeout(() => {}, 5_000);
      init?.signal?.addEventListener("abort", () => {
        clearTimeout(keepAlive);
        reject(init.signal?.reason);
      });
    })) as typeof fetch;
  const result = await awaitNvcfResult(pending(), {}, { timeoutMs: 40, intervalMs: 5 });
  assert.equal(result.status, 504);
});

test("a response that is not pending is returned untouched", async () => {
  const calls = stubFetch([() => pending()]);
  const ready = Response.json({ rankings: [] });
  assert.equal(await awaitNvcfResult(ready, {}), ready);
  assert.equal(calls.length, 0);
});
