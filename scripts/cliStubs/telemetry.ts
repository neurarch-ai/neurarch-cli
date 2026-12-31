/**
 * What the CLI gets in place of the web app's telemetry module (see `build:hf-cli`).
 * The CLI sends no product events, so it should not carry the client that would send them.
 */
export function track(_event: string, _props?: Record<string, unknown>): void { /* the CLI records nothing */ }
export function trackEvent(_event: string, _props?: Record<string, unknown>): void { /* the CLI records nothing */ }
