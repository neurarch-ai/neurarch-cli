/**
 * Text taken out of markup we do not control (release notes, a host's deprecation table), for a terminal line
 * or a Markdown cell. Not an HTML sanitizer: nothing here is written into a page as markup.
 */

/**
 * Removes tags until a pass changes nothing, so no removal can leave a tag behind.
 * A lone `<` or `>` stays: release notes say `>= 0.20` and `TP > 2`.
 */
export function stripTags(s: string): string {
  let out = s;
  for (let i = 0; i < 8; i++) {
    const next = out.replace(/<[^>]+>/g, '');
    if (next === out) break;
    out = next;
  }
  return out;
}

/** The three entities these sources use. `&amp;` is decoded last, so `&amp;quot;` stays the text `&quot;`. */
export function decodeEntities(s: string): string {
  return s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, '&');
}

/** One Markdown table cell: backslashes first, then the pipe, so an input backslash cannot unescape the pipe. */
export function mdCell(s: string): string {
  return s.replace(/\\/g, '\\\\').replace(/\|/g, '\\|').replace(/\r?\n/g, ' ');
}
