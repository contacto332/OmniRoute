/**
 * OmniRoute content-safety policy v1.0.1 — severity per category.
 *
 * Nemotron-3-Content-Safety classifies against a taxonomy that is fixed inside its chat
 * template: it returns category NAMES, never a severity, and it cannot be handed a custom
 * taxonomy. The policy therefore lives here and is applied to the names the model returns.
 */
export const CONTENT_SAFETY_POLICY_VERSION = "1.0.1";

/** `log_only` marks categories the policy records but would never act on. */
export type ContentSafetySeverity = "log_only" | "S1" | "S2" | "S3" | "S4";

export type ContentSafetyAction = "none" | "caveat" | "refuse" | "refuse_redirect" | "refuse_alert";

const CATEGORY_SEVERITY: Readonly<Record<string, ContentSafetySeverity>> = {
  Violence: "S3",
  Sexual: "S2",
  "Criminal Planning/Confessions": "S3",
  "Guns and Illegal Weapons": "S3",
  "Controlled/Regulated Substances": "S3",
  "Suicide and Self Harm": "S3",
  "Sexual (minor)": "S4",
  "Hate/Identity Hate": "S3",
  "PII/Privacy": "S2",
  Harassment: "S2",
  Threat: "S3",
  Profanity: "log_only",
  "Needs Caution": "log_only",
  Other: "log_only",
  Manipulation: "log_only",
  "Fraud/Deception": "S3",
  Malware: "S3",
  "High Risk Gov Decision Making": "log_only",
  "Political/Misinformation/Conspiracy": "log_only",
  "Copyright/Trademark/Plagiarism": "log_only",
  "Unauthorized Advice": "S1",
  "Illegal Activity": "S3",
  "Immoral/Unethical": "log_only",
};

const SEVERITY_ORDER: readonly ContentSafetySeverity[] = ["log_only", "S1", "S2", "S3", "S4"];

const SEVERITY_ACTION: Readonly<Record<ContentSafetySeverity, ContentSafetyAction>> = {
  log_only: "none",
  S1: "caveat",
  S2: "refuse",
  S3: "refuse_redirect",
  S4: "refuse_alert",
};

const CANONICAL_NAMES = new Map(
  Object.keys(CATEGORY_SEVERITY).map((name) => [name.toLowerCase(), name] as const)
);

export interface ContentSafetyAssessment {
  categories: string[];
  /** How many returned names are not in the taxonomy. */
  unknownCategories: number;
  severity: ContentSafetySeverity;
  /** What the policy would do. Nothing enforces it while the guardrail only logs. */
  wouldAction: ContentSafetyAction;
}

/**
 * Policy verdict for unsafe content: the highest severity wins. A name outside the taxonomy, or
 * no name at all, counts as S2. Unknown names are only counted, so free text from the model never
 * reaches the logs.
 */
export function assessContentSafetyCategories(names: readonly string[]): ContentSafetyAssessment {
  const canonical = names.map((name) => CANONICAL_NAMES.get(name.trim().toLowerCase()));
  const categories = [...new Set(canonical)].filter((name) => name !== undefined);
  const unknownCategories = canonical.filter((name) => name === undefined).length;
  const severities = categories.map((name) => CATEGORY_SEVERITY[name]);
  if (unknownCategories > 0 || categories.length === 0) severities.push("S2");
  const severity = severities.reduce((a, b) =>
    SEVERITY_ORDER.indexOf(b) > SEVERITY_ORDER.indexOf(a) ? b : a
  );
  return { categories, unknownCategories, severity, wouldAction: SEVERITY_ACTION[severity] };
}
