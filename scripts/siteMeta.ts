/**
 * siteMeta: the origin and social-card facts every page generator shares, so
 * that four generators cannot disagree about which host is canonical or what
 * the card says. Standard library only, cheap to import from any generator.
 */

/**
 * The canonical origin for every generated page: what goes in <link rel=
 * canonical>, og:url, og:image and the sitemap.
 *
 * It is `www` because the apex answers every path with a 307 to `www`. A
 * canonical or a sitemap entry that points at a redirect asks a crawler to
 * follow a temporary hop on every URL and to choose between two hosts for each
 * page, and a 307 says "temporary", which is the wrong signal for the one URL
 * we want indexed. scripts/vercel-routes.test.ts pins that no generated head
 * points at the apex.
 *
 * The API reason is older and still holds: fetch and curl -L both strip the
 * Authorization header when a redirect crosses origins, so an agent that
 * follows an apex endpoint printed on one of these pages sends its key, has it
 * removed in flight, and is told the key is invalid. scripts/api-host.test.ts
 * is that gate.
 */
export const SITE = 'https://www.neurarch.com';

/** The social card, and the sentence a screen reader or a blocked image gets
 *  in its place. The card carries no counts on purpose (see
 *  scripts/og-image/og-image.html), so this text does not either. */
export const OG_IMAGE = `${SITE}/og-image.png`;
export const OG_IMAGE_ALT = 'Neurarch: the release gate for the models you run yourself. Before a change goes live it checks the exact weights and code, what runs on load, a model that fits the GPU, and a prompt that renders the same.';

/** The og:image block every generated <head> carries. The alt text holds no
 *  character that needs escaping inside an attribute; keep it that way. */
export const OG_IMAGE_META = `<meta property="og:image" content="${OG_IMAGE}" />
  <meta property="og:image:width" content="1200" />
  <meta property="og:image:height" content="630" />
  <meta property="og:image:alt" content="${OG_IMAGE_ALT}" />`;
