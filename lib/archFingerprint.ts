/**
 * Server-side architecture fingerprint — a byte-for-byte port of
 * src/utils/dataLoop.ts::architectureFingerprint's hash so that server-written
 * training_jobs.arch_hash joins cleanly against the client-side dataloop_*
 * usage_events on the same key. KEEP IN LOCK-STEP with dataLoop.ts; the parity
 * test in src/utils/archFingerprintParity.test.ts fails if they diverge.
 *
 * Input is the untrusted architecture JSONB stored on the job row, so this is
 * defensive about shape: anything that doesn't look like a graph hashes to null
 * rather than throwing inside a webhook handler.
 */

/** Tiny deterministic string hash (FNV-1a, 32-bit) -> 8-char hex. */
function fnv1a(str: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

/**
 * Structural hash from the signature parts directly.
 *
 * Exists so an endpoint can VERIFY a fingerprint a client claims, without the
 * client having to ship the whole graph. `/api/train/outcome` accepts
 * (fingerprint, typeHistogram, connectionCount) from an exported training
 * script and recomputes the hash here: if it doesn't match, the row is a forgery
 * or a corruption and gets rejected. That turns "anyone can POST anything" into
 * "anyone can POST a structurally coherent graph they actually described",
 * which is a much smaller poisoning surface.
 *
 * The histogram is re-normalized (parsed, re-sorted, re-joined) rather than
 * trusted verbatim, so a caller cannot smuggle a hash match past us with
 * creative whitespace or ordering.
 */
export function architectureHashFromSignature(
  typeHistogram: unknown,
  connectionCount: unknown,
): string | null {
  if (typeof typeHistogram !== 'string') return null;
  // Require an actual number. Coercing would let null, '', and false through as
  // 0, so a payload that simply OMITTED the edge count would be accepted as a
  // zero-edge graph and hash to something plausible. A missing field must be a
  // rejection, not a default.
  if (typeof connectionCount !== 'number') return null;
  const edges = connectionCount;
  if (!Number.isInteger(edges) || edges < 0) return null;

  const counts = new Map<string, number>();
  for (const part of typeHistogram.split('|')) {
    if (!part) continue;
    const idx = part.lastIndexOf(':');
    if (idx <= 0) return null;                       // malformed segment
    const type = part.slice(0, idx);
    const n = Number(part.slice(idx + 1));
    if (!Number.isInteger(n) || n <= 0) return null; // malformed count
    counts.set(type, (counts.get(type) ?? 0) + n);
  }
  if (counts.size === 0) return null;

  const normalized = [...counts.entries()]
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([t, n]) => `${t}:${n}`)
    .join('|');
  return fnv1a(`${normalized}#e${edges}`);
}

/**
 * Structural hash of an architecture-shaped JSON value, or null when the value
 * doesn't carry a components array. Signature mirrors the client exactly:
 * sorted "type:count" histogram + "#e<edgeCount>".
 */
export function architectureHashFromJson(architecture: unknown): string | null {
  if (!architecture || typeof architecture !== 'object') return null;
  const arch = architecture as { components?: unknown; connections?: unknown };
  if (!Array.isArray(arch.components) || arch.components.length === 0) return null;

  const counts = new Map<string, number>();
  for (const c of arch.components) {
    const type = (c && typeof c === 'object' && typeof (c as { type?: unknown }).type === 'string')
      ? (c as { type: string }).type
      : 'unknown';
    counts.set(type, (counts.get(type) ?? 0) + 1);
  }
  const histogram = [...counts.entries()]
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([t, n]) => `${t}:${n}`)
    .join('|');
  const edgeCount = Array.isArray(arch.connections) ? arch.connections.length : 0;
  return fnv1a(`${histogram}#e${edgeCount}`);
}

/**
 * Read a fingerprint a caller put in a query string, or null.
 *
 * `GET /api/v1/history` takes exactly one thing from the internet and this is
 * it, so the whole untrusted surface of that action is this function. Vercel
 * hands `req.query.x` back as `string | string[] | undefined`, and an array
 * (`?fingerprint=a&fingerprint=b`) must be a rejection rather than a silent
 * pick of one element: the caller asked about two structures and would be
 * answered about one. Everything the hashes above emit is eight lower-case hex
 * characters, so anything else is not a fingerprint we ever wrote.
 */
export function readFingerprintParam(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const fp = value.trim().toLowerCase();
  return /^[0-9a-f]{8}$/.test(fp) ? fp : null;
}
