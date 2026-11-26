const CODE_SEGMENT_REGEX = /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)/;
const INLINE_MATH_REGEX =
  /(?<!\\)(?<!\$)\$(?!\$)(?!\s)([^\n$]+?)(?<!\s)(?<!\\)\$(?!\$)(?!\d)/g;

/**
 * Insert missing whitespace around inline `$...$` LaTeX spans adjacent to
 * alphanumeric or `%` prose tokens (e.g. `1.5-2.0$\times$` -> `1.5-2.0 $\times$`),
 * while leaving code blocks, inline code, display math `$$...$$`, and currency untouched.
 */
export function normalizeInlineLatexSpacing(markdown: string): string {
  if (!markdown || !markdown.includes("$")) {
    return markdown;
  }

  const segments = markdown.split(CODE_SEGMENT_REGEX);
  for (let i = 0; i < segments.length; i += 2) {
    const segment = segments[i];
    if (!segment || !segment.includes("$")) {
      continue;
    }

    segments[i] = segment.replace(
      INLINE_MATH_REGEX,
      (fullMatch, _inner, offset: number) => {
        const prevChar = offset > 0 ? segment[offset - 1] : "";
        const nextIndex = offset + fullMatch.length;
        const nextChar = nextIndex < segment.length ? segment[nextIndex] : "";

        const prefix = prevChar && /[A-Za-z0-9%]/.test(prevChar) ? " " : "";
        const suffix = nextChar && /[A-Za-z0-9]/.test(nextChar) ? " " : "";
        return `${prefix}${fullMatch}${suffix}`;
      }
    );
  }

  return segments.join("");
}
