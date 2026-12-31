/**
 * What the CLI gets in place of the web app's toast module (see `build:hf-cli`): a terminal has no toasts,
 * and the real module brings a React component library with it.
 */
const none = (_msg: string, _action?: unknown): void => { /* nothing to show in a terminal */ };
export const toast = { success: none, error: none, warning: none, warn: none, info: none };
