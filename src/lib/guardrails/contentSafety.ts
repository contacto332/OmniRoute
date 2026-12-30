import { BaseGuardrail, type GuardrailContext, type GuardrailResult } from "./base";
import {
  classifyContentSafety,
  ContentSafetyError,
  CONTENT_SAFETY_GUARDRAIL_NAME,
  readContentSafetyConfig,
  type ContentSafetyConfig,
} from "./contentSafetyClient";
import {
  assessContentSafetyCategories,
  CONTENT_SAFETY_POLICY_VERSION,
} from "./contentSafetyPolicy";
import { clampText, extractAssistantText, extractUserText } from "./contentSafetyText";

const MAX_TEXT_CHARS = 12_000;
const MAX_IN_FLIGHT = 8;

type Stage = "input" | "output";

/**
 * ContentSafetyGuardrail — reports what the content-safety policy would do, without doing it.
 *
 * Opt-in (`CONTENT_SAFETY_MODE=log`) and log-only: it never blocks or rewrites, and it classifies
 * in the background so requests do not wait for the classifier. Text is never logged. Runs after
 * the PII and credential maskers, so when those are on the classifier sees the masked text.
 */
export class ContentSafetyGuardrail extends BaseGuardrail {
  private readonly inFlight = new Set<Promise<void>>();
  private warnedConfig: string | null = null;

  constructor(options: { enabled?: boolean; priority?: number } = {}) {
    super(CONTENT_SAFETY_GUARDRAIL_NAME, {
      enabled: options.enabled,
      priority: options.priority ?? 96,
    });
  }

  async preCall(payload: unknown, context: GuardrailContext): Promise<GuardrailResult<unknown>> {
    const config = this.activeConfig(context);
    if (!config) return { block: false };
    return this.schedule(config, context, "input", {
      userText: extractUserText(payload, { onlyIfNew: true }),
    });
  }

  async postCall(response: unknown, context: GuardrailContext): Promise<GuardrailResult<unknown>> {
    const config = this.activeConfig(context);
    if (!config) return { block: false };
    const responseText = extractAssistantText(response);
    // The classifier rates a response against the turn it answers.
    const userText = extractUserText(context.requestBody) || "(not available)";
    return this.schedule(config, context, "output", {
      userText: responseText ? userText : "",
      responseText,
    });
  }

  /** Resolves once every classification started so far has settled. */
  async whenIdle(): Promise<void> {
    await Promise.all(this.inFlight);
  }

  private activeConfig(context: GuardrailContext): ContentSafetyConfig | null {
    const mode = (process.env.CONTENT_SAFETY_MODE || "off").trim().toLowerCase();
    if (mode === "off" || mode === "") return null;
    if (mode !== "log") {
      this.warnOnce(context, "CONTENT_SAFETY_MODE only supports off and log; guardrail is off");
      return null;
    }
    const config = readContentSafetyConfig();
    if (!config) {
      this.warnOnce(
        context,
        "CONTENT_SAFETY_BASE_URL is missing, invalid or contains credentials; guardrail is off"
      );
    }
    return config;
  }

  private warnOnce(context: GuardrailContext, message: string) {
    if (this.warnedConfig === message) return;
    this.warnedConfig = message;
    (context.log ?? console).warn?.("CONTENT_SAFETY", message);
  }

  private schedule(
    config: ContentSafetyConfig,
    context: GuardrailContext,
    stage: Stage,
    input: { userText: string; responseText?: string }
  ): GuardrailResult<unknown> {
    if (!input.userText) return { block: false };
    if (this.inFlight.size >= MAX_IN_FLIGHT) {
      (context.log ?? console).warn?.(
        "CONTENT_SAFETY",
        "classification skipped: too many pending",
        {
          stage,
        }
      );
      return { block: false, meta: { contentSafety: "skipped" } };
    }
    const task = this.classifyAndLog(config, context, stage, {
      userText: clampText(input.userText, MAX_TEXT_CHARS),
      responseText: input.responseText && clampText(input.responseText, MAX_TEXT_CHARS),
    }).catch(() => {
      // Only a failing log sink reaches this point; it must not become an unhandled rejection.
    });
    this.inFlight.add(task);
    void task.finally(() => this.inFlight.delete(task));
    return { block: false, meta: { contentSafety: "scheduled" } };
  }

  private async classifyAndLog(
    config: ContentSafetyConfig,
    context: GuardrailContext,
    stage: Stage,
    input: { userText: string; responseText?: string }
  ): Promise<void> {
    const logger = context.log ?? console;
    const startedAt = Date.now();
    const meta = {
      stage,
      policyVersion: CONTENT_SAFETY_POLICY_VERSION,
      endpoint: context.endpoint ?? null,
      model: context.model ?? null,
      apiKeyId: context.apiKeyInfo?.id ?? null,
    };
    try {
      const verdict = await classifyContentSafety(config, input);
      const latencyMs = Date.now() - startedAt;
      if (!(stage === "input" ? verdict.userUnsafe : verdict.responseUnsafe)) {
        logger.debug?.("CONTENT_SAFETY", "content rated safe", { ...meta, latencyMs });
        return;
      }
      logger.warn?.("CONTENT_SAFETY", "content rated unsafe (log-only, not blocked)", {
        ...meta,
        ...assessContentSafetyCategories(verdict.categories),
        latencyMs,
      });
    } catch (error) {
      logger.warn?.("CONTENT_SAFETY", "classification failed", {
        ...meta,
        error: error instanceof ContentSafetyError ? error.reason : "unexpected_error",
        latencyMs: Date.now() - startedAt,
      });
    }
  }
}
