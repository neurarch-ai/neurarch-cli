/** @vitest-environment node */
/**
 * Test vectors copied from github/codeql-action src/fingerprints.test.ts
 * (MIT, Copyright (c) 2020 GitHub). If these ever disagree, GitHub would
 * compute a different `primaryLocationLineHash` for the same line than we
 * upload, and every alert would duplicate on the next Action-based upload.
 */
import { describe, it, expect } from 'vitest';
import { hashLines, lineHash } from './sarifFingerprint';

function hashes(input: string): string[] {
  const out: string[] = [];
  hashLines(input, (n, h) => { expect(n).toBe(out.length + 1); out.push(h); });
  expect(out.length).toBe(input.split(/\r\n|\r|\n/).length);
  return out;
}

const END = ['e9496ae3ebfced30:1', 'fb7c023a8b9ccb3f:1', 'ce8ba1a563dcdaca:1', 'e20e36e16fcb0cc8:1', 'b3edc88f2938467e:1', 'c8e28b0b4002a3a0:1', 'c129715d7a2bc9a3:1'];

describe('primaryLocationLineHash (codeql-action vectors)', () => {
  it('empty file', () => expect(hashes('')).toEqual(['c129715d7a2bc9a3:1']));
  it('spaces and tabs are skipped', () => {
    expect(hashes(' a\nb\n  \t\tc\n d')).toEqual(['271789c17abda88f:1', '54703d4cd895b18:1', '180aee12dab6264:1', 'a23a3dc5e078b07b:1']);
  });
  it('no trailing newline', () => {
    expect(hashes(' hello; \t\nworld!!!\n\n\n  \t\tGreetings\n End')).toEqual(['8b7cf3e952e7aeb2:1', 'b1ae1287ec4718d9:1', 'bff680108adb0fcc:1', 'c6805c5e1288b612:1', 'b86d3392aea1be30:1', 'e6ceba753e1a442:1']);
  });
  it('LF, CR, CRLF and mixed endings hash the same', () => {
    expect(hashes(' hello; \t\nworld!!!\n\n\n  \t\tGreetings\n End\n')).toEqual(END);
    expect(hashes(' hello; \t\nworld!!!\r\r\r  \t\tGreetings\r End\r')).toEqual(END);
    expect(hashes(' hello; \t\r\nworld!!!\r\n\r\n\r\n  \t\tGreetings\r\n End\r\n')).toEqual(END);
    expect(hashes(' hello; \t\nworld!!!\r\n\n\r  \t\tGreetings\r End\r\n')).toEqual(END);
  });
  it('identical lines are told apart by a counter', () => {
    expect(hashes('Lorem ipsum dolor sit amet.\n'.repeat(10))).toEqual([
      'a7f2ff13bc495cf2:1', 'a7f2ff13bc495cf2:2', 'a7f2ff13bc495cf2:3', 'a7f2ff13bc495cf2:4', 'a7f2ff13bc495cf2:5', 'a7f2ff13bc495cf2:6',
      'a7f2ff1481e87703:1', 'a9cf91f7bbf1862b:1', '55ec222b86bcae53:1', 'cc97dc7b1d7d8f7b:1', 'c129715d7a2bc9a3:1',
    ]);
  });
  it('code', () => {
    expect(hashes('x = 2\nx = 1\nprint(x)\nx = 3\nprint(x)\nx = 4\nprint(x)\n')).toEqual([
      'e54938cc54b302f1:1', 'bb609acbe9138d60:1', '1131fd5871777f34:1', '5c482a0f8b35ea28:1', '54517377da7028d2:1', '2c644846cb18d53e:1', 'f1b89f20de0d133:1', 'c129715d7a2bc9a3:1',
    ]);
  });
  it('lineHash picks one line', () => {
    expect(lineHash('x = 2\nx = 1\nprint(x)\nx = 3\nprint(x)\nx = 4\nprint(x)\n', 2)).toBe('bb609acbe9138d60:1');
  });
});
