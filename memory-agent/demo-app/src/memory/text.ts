// Port of memory_agent/text.py: normalization and token counting shared by the store and the UI.

const WORD = /[a-z0-9]+/g;

export const STOPWORDS = new Set(
  (
    "a an and are as at be but by did do does for from had has have how i in is it its me my of on or our s so t " +
    "that the their them they this to was we were what when where which who why will with you your"
  ).split(" "),
);

/** Lowercase, strip accents and punctuation, collapse whitespace: the form every match uses. */
export function normalize(text: string): string {
  const stripped = text.normalize("NFKD").replace(/\p{M}/gu, "");
  return (stripped.toLowerCase().match(WORD) ?? []).join(" ");
}

export function words(text: string): string[] {
  return normalize(text).match(WORD) ?? [];
}

export function searchTerms(text: string): string[] {
  return words(text).filter((w) => !STOPWORDS.has(w));
}

/** Whole-word match of `needle` in `haystack` after normalizing both. */
export function contains(haystack: string, needle: string): boolean {
  const n = normalize(needle);
  if (!n) return false;
  return ` ${normalize(haystack)} `.includes(` ${n} `);
}

/** Python's round(): half to even, so token counts match the training env exactly. */
export function pyRound(x: number): number {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (Math.abs(diff - 0.5) < 1e-9) return floor % 2 === 0 ? floor : floor + 1;
  return Math.round(x);
}

/** A tokenizer-free token estimate (about 1.3 tokens per word), stable across models. */
export function countTokens(text: string): number {
  const pieces = text.match(/[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu) ?? [];
  return pyRound(pieces.length * 1.3);
}
