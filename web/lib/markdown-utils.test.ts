import test from "node:test";
import assert from "node:assert/strict";
import { normalizeInlineLatexSpacing } from "./markdown-utils";

test("inserts missing spaces around inline LaTeX spans adjacent to text", () => {
  const input =
    "Yields 1.5-2.0$\\times$ speedup and up to 2.6$\\times$smaller error.";
  assert.equal(
    normalizeInlineLatexSpacing(input),
    "Yields 1.5-2.0 $\\times$ speedup and up to 2.6 $\\times$ smaller error."
  );
});

test("preserves spaced math, parenthesized math, currency, display math, and code", () => {
  const input = [
    "Already spaced 1.5-2.0 $\\times$ and ($x$) stay intact.",
    "Currency $5-$10 and $$a+b$$ and `1.5$\\times$` stay intact.",
    "```bash\necho 1.5$\\times$ $HOME\n```",
  ].join("\n");

  assert.equal(normalizeInlineLatexSpacing(input), input);
});
