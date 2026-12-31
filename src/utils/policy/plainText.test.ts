import { describe, expect, it } from 'vitest';
import { decodeEntities, mdCell, stripTags } from './plainText';

describe('plain text out of markup we do not control', () => {
  it('strips tags until none is left, and keeps a comparison sign', () => {
    expect(stripTags('a <b>bold</b> word')).toBe('a bold word');
    for (const nested of ['<scr<script>ipt>alert(1)', '<<b>script>x', '<scr<b>ipt>y</scr</b>ipt>']) expect(stripTags(nested), nested).not.toMatch(/<[a-z/]/i);
    expect(stripTags('needs vLLM >= 0.20 and TP > 2, or TP < 8')).toBe('needs vLLM >= 0.20 and TP > 2, or TP < 8');
  });
  it('decodes &amp; last, so an escaped entity stays text', () => {
    expect(decodeEntities('R&amp;D &quot;x&quot; it&#39;s')).toBe('R&D "x" it\'s');
    expect(decodeEntities('&amp;quot;')).toBe('&quot;');
  });
  it('a table cell cannot be ended by a pipe, with or without a backslash in front', () => {
    expect(mdCell('a|b')).toBe('a\\|b');
    expect(mdCell('a\\|b')).toBe('a\\\\\\|b');
    expect(mdCell('one\ntwo')).toBe('one two');
  });
});
