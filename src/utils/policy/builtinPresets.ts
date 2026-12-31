/**
 * Presets that ship with the CLI, so `extends: neurarch>strict` works offline
 * and in a test. Written as YAML text and read by the same parser as a user's
 * file, so a built-in cannot use a field a user's file cannot.
 */
export const BUILTIN_PRESETS: Record<string, string> = {
  // The checkers' own severities. Exists so a file can say so explicitly.
  recommended: `version: 1
`,
  // Rollout mode: report everything, block nothing. For the first weeks in a
  // repo, before anyone has baselined or waived what is already there.
  advisory: `version: 1
rules:
  "*": warn
`,
  // Borderline is a fail, and an expired waiver stops the run.
  strict: `version: 1
rules:
  layout/stage-memory-borderline: block
  layout/pipeline-bubble: block
  serve/memory-over-card: block
  memory/*: block
  budget/*: block
  policy/waiver-expired: block
  policy/waiver-invalid: block
`,
};

/**
 * Rule ids that were renamed, old -> new. A waiver or override written against
 * the old id keeps working and says so. Empty until a rule is renamed; the
 * mechanism is tested with a policy-provided map.
 */
export const RULE_RENAMES: Record<string, string> = {};
