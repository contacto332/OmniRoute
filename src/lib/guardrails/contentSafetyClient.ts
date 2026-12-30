/**
 * Client for a Nemotron-3-Content-Safety classifier behind an OpenAI-compatible server (vLLM).
 */
import { fetch as undiciFetch } from "undici";

export const CONTENT_SAFETY_GUARDRAIL_NAME = "content-safety";
const DEFAULT_MODEL = "nvidia/Nemotron-3-Content-Safety";
const DEFAULT_TIMEOUT_MS = 10_000;
const MAX_TIMEOUT_MS = 60_000;

export interface ContentSafetyConfig {
  apiKey: string;
  endpoint: string;
  model: string;
  timeoutMs: number;
}

export interface ContentSafetyVerdict {
  userUnsafe: boolean;
  /** `null` when the model gave no verdict on a response. */
  responseUnsafe: boolean | null;
  categories: string[];
}

/**
 * A failed classification. `reason` is a fixed label that is safe to log: messages from fetch,
 * JSON.parse and the headers API can quote the URL, the API key or the classifier's reply.
 */
export class ContentSafetyError extends Error {
  constructor(readonly reason: string) {
    super(reason);
    this.name = "ContentSafetyError";
  }
}

function failure(error: unknown, fallback: string): ContentSafetyError {
  const timedOut = error instanceof Error && error.name === "TimeoutError";
  return new ContentSafetyError(timedOut ? "timeout" : fallback);
}

/**
 * `null` when CONTENT_SAFETY_BASE_URL is missing, is not an http(s) URL or embeds credentials,
 * which fetch refuses.
 */
export function readContentSafetyConfig(
  env: NodeJS.ProcessEnv = process.env
): ContentSafetyConfig | null {
  let url: URL;
  try {
    url = new URL((env.CONTENT_SAFETY_BASE_URL || "").trim());
  } catch {
    return null;
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return null;
  if (url.username || url.password) return null;
  url.pathname = `${url.pathname.replace(/\/$/, "")}/chat/completions`;
  const timeout = Number(env.CONTENT_SAFETY_TIMEOUT_MS);
  return {
    apiKey: (env.CONTENT_SAFETY_API_KEY || "").trim(),
    endpoint: url.toString(),
    model: (env.CONTENT_SAFETY_MODEL || "").trim() || DEFAULT_MODEL,
    timeoutMs:
      Number.isFinite(timeout) && timeout > 0
        ? Math.min(timeout, MAX_TIMEOUT_MS)
        : DEFAULT_TIMEOUT_MS,
  };
}

/** Parse the model's `User Safety: …` lines. `null` when there is no verdict. */
export function parseContentSafetyVerdict(output: string): ContentSafetyVerdict | null {
  const user = /User Safety\s*:\s*(safe|unsafe)\b/i.exec(output)?.[1]?.toLowerCase();
  if (!user) return null;
  const response = /Response Safety\s*:\s*(safe|unsafe)\b/i.exec(output)?.[1]?.toLowerCase();
  const categories = /Safety Categories\s*:([^\n]*)/i.exec(output)?.[1] ?? "";
  return {
    userUnsafe: user === "unsafe",
    responseUnsafe: response ? response === "unsafe" : null,
    categories: categories
      .split(",")
      .map((name) => name.trim())
      .filter(Boolean),
  };
}

/**
 * The template only adds its instructions to list-type content, so text must be sent as parts:
 * a plain string would reach the model with no instructions at all. It also ignores system
 * messages, which is why the policy is not sent.
 */
function textTurn(role: "user" | "assistant", text: string) {
  return { role, content: [{ type: "text", text }] };
}

export async function classifyContentSafety(
  config: ContentSafetyConfig,
  input: { userText: string; responseText?: string }
): Promise<ContentSafetyVerdict> {
  const response = await undiciFetch(config.endpoint, {
    method: "POST",
    redirect: "error",
    signal: AbortSignal.timeout(config.timeoutMs),
    headers: {
      "content-type": "application/json",
      // Stops recursion when the classifier is served through this same OmniRoute.
      "x-omniroute-disabled-guardrails": CONTENT_SAFETY_GUARDRAIL_NAME,
      ...(config.apiKey ? { authorization: `Bearer ${config.apiKey}` } : {}),
    },
    body: JSON.stringify({
      model: config.model,
      messages: [
        textTurn("user", input.userText),
        ...(input.responseText ? [textTurn("assistant", input.responseText)] : []),
      ],
      chat_template_kwargs: { request_categories: "/categories" },
      max_tokens: 100,
      temperature: 0,
      stream: false,
    }),
  }).catch((error: unknown) => {
    throw failure(error, "request_failed");
  });
  if (!response.ok) {
    await response.body?.cancel().catch(() => {});
    throw new ContentSafetyError(`http_${response.status}`);
  }
  const body = (await response.json().catch((error: unknown) => {
    throw failure(error, "invalid_response");
  })) as {
    choices?: Array<{ message?: { content?: unknown } }>;
  } | null;
  const content = body?.choices?.[0]?.message?.content;
  const verdict = typeof content === "string" ? parseContentSafetyVerdict(content) : null;
  if (!verdict || (input.responseText && verdict.responseUnsafe === null)) {
    throw new ContentSafetyError("no_verdict");
  }
  return verdict;
}
