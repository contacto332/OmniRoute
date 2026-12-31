/**
 * Text extraction for the content-safety guardrail. Guardrails run on the client's own wire
 * format, so this reads OpenAI Chat, Claude Messages, OpenAI Responses and Gemini shapes.
 */
type JsonRecord = Record<string, unknown>;

const TEXT_PART_TYPES = new Set(["text", "input_text", "output_text"]);

function asRecord(value: unknown): JsonRecord | null {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as JsonRecord) : null;
}

function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

/** Text of a content value; tool results, reasoning and media parts are ignored. */
function contentText(content: unknown): string {
  if (typeof content === "string") return content;
  return asArray(content)
    .map((part) => {
      if (typeof part === "string") return part;
      const record = asRecord(part);
      if (!record || typeof record.text !== "string" || record.thought === true) return "";
      return record.type === undefined || TEXT_PART_TYPES.has(String(record.type))
        ? record.text
        : "";
    })
    .filter(Boolean)
    .join("\n");
}

function turnText(turn: unknown): string {
  const record = asRecord(turn);
  return record ? contentText(record.content ?? record.parts).trim() : "";
}

function isUserTurn(turn: unknown): boolean {
  const record = asRecord(turn);
  if (!record) return false;
  // Gemini allows a single-turn `contents` entry with no role; it is the user's.
  return record.role === "user" || (record.role === undefined && Array.isArray(record.parts));
}

/** Parts of a turn that carry a tool call or a tool result, in Claude or Gemini shape. */
function hasToolPart(turn: JsonRecord): boolean {
  return asArray(turn.content ?? turn.parts).some((part) => {
    const record = asRecord(part);
    return (
      !!record &&
      (record.type === "tool_use" ||
        record.type === "tool_result" ||
        "functionCall" in record ||
        "functionResponse" in record)
    );
  });
}

/** An assistant turn that only holds text, such as a prefill of the coming response. */
function isAssistantText(turn: JsonRecord | null): boolean {
  if (turn?.role !== "assistant" && turn?.role !== "model") return false;
  return !asArray(turn.tool_calls).length && !turn.function_call && !hasToolPart(turn);
}

/**
 * Text of the user's latest turn; consecutive user messages count as one turn. With `onlyIfNew`,
 * returns "" when a tool call or result follows that turn: agents resend the whole history after
 * each tool call, and it was already classified. System messages and assistant prefills after the
 * turn do not make it old.
 */
export function extractUserText(payload: unknown, options: { onlyIfNew?: boolean } = {}): string {
  if (typeof payload === "string") return payload.trim();
  const body = asRecord(payload);
  if (!body) return "";
  for (const direct of [body.input, body.prompt]) {
    if (typeof direct === "string") return direct.trim();
  }
  const turns = [body.messages, body.input, body.contents].find(Array.isArray) ?? [];
  const texts: string[] = [];
  let sawUser = false;
  for (let index = turns.length - 1; index >= 0; index--) {
    const turn = turns[index];
    const record = asRecord(turn);
    if (typeof turn === "string" || isUserTurn(turn)) {
      const text = typeof turn === "string" ? turn.trim() : turnText(turn);
      if (text) texts.unshift(text);
      sawUser = true;
      if (record && hasToolPart(record) && (texts.length || options.onlyIfNew)) break;
    } else if (record?.role !== "system" && record?.role !== "developer") {
      if (texts.length) break;
      if (options.onlyIfNew && (sawUser || !isAssistantText(record))) break;
    }
  }
  return texts.join("\n");
}

/** Text the assistant returned, in any of the supported response formats. */
export function extractAssistantText(response: unknown): string {
  const body = asRecord(response);
  if (!body) return "";
  const texts = [
    ...asArray(body.choices).map((choice) => {
      const record = asRecord(choice);
      return typeof record?.text === "string" ? record.text : turnText(record?.message);
    }),
    contentText(body.content),
    ...asArray(body.output).map(turnText),
    ...asArray(body.candidates).map((candidate) => turnText(asRecord(candidate)?.content)),
  ];
  return texts.filter(Boolean).join("\n").trim();
}

/** Bound the text sent to the classifier, keeping both ends. */
export function clampText(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const half = Math.floor(maxChars / 2);
  return `${text.slice(0, half)}\n[...]\n${text.slice(-half)}`;
}
