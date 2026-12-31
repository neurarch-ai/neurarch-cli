/**
 * `partialFingerprints.primaryLocationLineHash`, computed the way GitHub's
 * codeql-action computes it, so a result uploaded through the code scanning
 * API (which does not fill it in) deduplicates exactly like one uploaded
 * through `github/codeql-action/upload-sarif` (which does).
 *
 * Ported from github/codeql-action src/fingerprints.ts (`hash`), with the
 * `long` package replaced by 64-bit BigInt arithmetic and the file stream by a
 * string. The test vectors in sarifFingerprint.test.ts are codeql-action's own
 * (src/fingerprints.test.ts), so a divergence from GitHub's hash fails CI.
 *
 * ---------------------------------------------------------------------------
 * MIT License
 *
 * Copyright (c) 2020 GitHub
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * ---------------------------------------------------------------------------
 */

const tab = '\t'.charCodeAt(0);
const space = ' '.charCodeAt(0);
const lf = '\n'.charCodeAt(0);
const cr = '\r'.charCodeAt(0);
const EOF = 65535;
const BLOCK_SIZE = 100;
const MOD = 37n;

/** Signed 64-bit wraparound, as `Long` does. */
const i64 = (x: bigint) => BigInt.asIntN(64, x);

function computeFirstMod(): bigint {
  let firstMod = 1n;
  for (let i = 0; i < BLOCK_SIZE; i++) firstMod = i64(firstMod * MOD);
  return firstMod;
}
const FIRST_MOD = computeFirstMod();

/**
 * Call `callback(lineNumber, hash)` for every line of `text`, 1-based. The hash
 * covers the first 100 non-space, non-tab characters from the start of the
 * line, with line endings normalised to `\n`.
 */
export function hashLines(text: string, callback: (lineNumber: number, hash: string) => void): void {
  const window: number[] = Array(BLOCK_SIZE).fill(0);
  const lineNumbers: number[] = Array(BLOCK_SIZE).fill(-1);
  let hashRaw = 0n;
  let index = 0;
  let lineNumber = 0;
  let lineStart = true;
  let prevCR = false;
  const hashCounts: Record<string, number> = {};

  const outputHash = () => {
    const hashValue = BigInt.asUintN(64, hashRaw).toString(16);
    hashCounts[hashValue] = (hashCounts[hashValue] ?? 0) + 1;
    callback(lineNumbers[index], `${hashValue}:${hashCounts[hashValue]}`);
    lineNumbers[index] = -1;
  };

  const updateHash = (current: number) => {
    const begin = window[index];
    window[index] = current;
    hashRaw = i64(i64(MOD * hashRaw) + BigInt(current) - i64(FIRST_MOD * BigInt(begin)));
    index = (index + 1) % BLOCK_SIZE;
  };

  const processCharacter = (ch: number) => {
    let current = ch;
    if (current === space || current === tab || (prevCR && current === lf)) {
      prevCR = false;
      return;
    }
    if (current === cr) {
      current = lf;
      prevCR = true;
    } else {
      prevCR = false;
    }
    if (lineNumbers[index] !== -1) outputHash();
    if (lineStart) {
      lineStart = false;
      lineNumber++;
      lineNumbers[index] = lineNumber;
    }
    if (current === lf) lineStart = true;
    updateHash(current);
  };

  for (let i = 0; i < text.length; ++i) processCharacter(text.charCodeAt(i));
  processCharacter(EOF);
  for (let i = 0; i < BLOCK_SIZE; i++) {
    if (lineNumbers[index] !== -1) outputHash();
    updateHash(0);
  }
}

/** The `primaryLocationLineHash` for one line (1-based) of `text`. */
export function lineHash(text: string, line: number): string | undefined {
  let out: string | undefined;
  hashLines(text, (n, h) => { if (n === line) out = h; });
  return out;
}

/** Every line's hash at once, for files with several results. */
export function allLineHashes(text: string): Map<number, string> {
  const m = new Map<number, string>();
  hashLines(text, (n, h) => m.set(n, h));
  return m;
}
