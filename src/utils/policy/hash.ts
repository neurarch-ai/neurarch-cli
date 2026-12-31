/**
 * FNV-1a, 64-bit, as 16 hex characters. Not a security hash: it only has to
 * be stable across runs, machines and Node versions, and synchronous with no
 * `node:crypto`, so the same function runs in the CLI bundle and in a test.
 */
const OFFSET = 0xcbf29ce484222325n;
const PRIME = 0x100000001b3n;
const MASK = (1n << 64n) - 1n;

export function stableHash(s: string): string {
  let h = OFFSET;
  const bytes = new TextEncoder().encode(s);
  for (const b of bytes) {
    h ^= BigInt(b);
    h = (h * PRIME) & MASK;
  }
  return h.toString(16).padStart(16, '0');
}
