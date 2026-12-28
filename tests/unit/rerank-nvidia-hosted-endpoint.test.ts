import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const TEST_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-rerank-nvidia-"));
process.env.DATA_DIR = TEST_DATA_DIR;

const core = await import("../../src/lib/db/core.ts");
const { getRerankProvider } = await import("../../open-sse/config/rerankRegistry.ts");
const { handleRerank, transformRequestForProvider, transformResponseFromProvider } =
  await import("../../open-sse/handlers/rerank.ts");

const originalFetch = globalThis.fetch;

test.afterEach(() => {
  globalThis.fetch = originalFetch;
});

test.after(async () => {
  // Let the fire-and-forget call-log writes settle before closing the DB handle.
  await new Promise((resolve) => setTimeout(resolve, 50));
  core.resetDbInstance();
  fs.rmSync(TEST_DATA_DIR, { recursive: true, force: true });
});

interface CapturedCall {
  url: string;
  body: Record<string, unknown>;
}

async function rerankAndCapture(model: string) {
  const calls: CapturedCall[] = [];
  globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
    calls.push({ url: String(url), body: JSON.parse(String(init?.body)) });
    // The hosted API answers with index + logit only: it never echoes the passage text.
    return Response.json({
      rankings: [
        { index: 1, logit: 4.5 },
        { index: 2, logit: 0 },
        { index: 0, logit: -3.25 },
      ],
    });
  }) as typeof fetch;

  const response = (await handleRerank({
    model,
    query: "what is AI?",
    documents: ["cats", { text: "artificial intelligence" }, "robots"],
    top_n: 2,
    return_documents: true,
    credentials: { apiKey: "test-key" },
  })) as Response;
  assert.equal(calls.length, 1);
  return { call: calls[0], response };
}

test("NVIDIA rerank posts to the hosted per-model retrieval endpoint", async () => {
  const { call, response } = await rerankAndCapture("nvidia/llama-nemotron-rerank-1b-v2");
  assert.equal(response.status, 200);
  assert.equal(
    call.url,
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-nemotron-rerank-1b-v2/reranking"
  );
  assert.deepEqual(call.body, {
    model: "nvidia/llama-nemotron-rerank-1b-v2",
    query: { text: "what is AI?" },
    passages: [{ text: "cats" }, { text: "artificial intelligence" }, { text: "robots" }],
  });
});

test("NVIDIA rerank keeps the vendor prefix and writes dots as underscores in the URL", async () => {
  // Not in the curated list, so parseRerankModel strips the provider prefix.
  const { call } = await rerankAndCapture("nvidia/llama-3.2-nv-rerankqa-1b-v2");
  assert.equal(
    call.url,
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-3_2-nv-rerankqa-1b-v2/reranking"
  );
  assert.equal(call.body.model, "nvidia/llama-3.2-nv-rerankqa-1b-v2");
});

test("NVIDIA rerank honors top_n and fills document text from the caller's documents", async () => {
  const { response } = await rerankAndCapture("nvidia/llama-nemotron-rerank-1b-v2");
  const body = await response.json();
  assert.deepEqual(body.results, [
    { index: 1, relevance_score: 4.5, document: { text: "artificial intelligence" } },
    { index: 2, relevance_score: 0, document: { text: "robots" } },
  ]);
});

test("NVIDIA rerank sorts unordered rankings before truncating to top_n", () => {
  const result = transformResponseFromProvider(
    getRerankProvider("nvidia"),
    {
      rankings: [
        { index: 0, logit: -1 },
        { index: 1, logit: 2 },
      ],
    },
    { documents: ["a", "b"], top_n: 1, return_documents: false }
  );
  assert.deepEqual(result.results, [{ index: 1, relevance_score: 2 }]);
});

test("NVIDIA rerank request omits top_n, which is applied locally", () => {
  const request = transformRequestForProvider(getRerankProvider("nvidia"), {
    model: "nvidia/llama-nemotron-rerank-1b-v2",
    query: "q",
    documents: ["a"],
    top_n: 1,
  });
  assert.equal("top_n" in request, false);
});
