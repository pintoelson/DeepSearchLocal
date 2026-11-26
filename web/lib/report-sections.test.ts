import test from "node:test";
import assert from "node:assert/strict";
import {
  applySynthesisChunk,
  assembleReportMarkdown,
  createEmptySectionDraftState,
  mergeChunkPreviewMap,
} from "./report-sections";

test("assembles topic heading and sections in outline order during initial synthesis", () => {
  const outline = ["1. Architecture", "2. Memory Bandwidth", "3. Latency"];
  let state = createEmptySectionDraftState();

  state = applySynthesisChunk(state, {
    section: "1. Architecture",
    chunk: "Overview text ",
    replace: false,
  });
  state = applySynthesisChunk(state, {
    section: "1. Architecture",
    chunk: "continued.",
    replace: false,
  });
  state = applySynthesisChunk(state, {
    section: "3. Latency",
    chunk: "Latency details.",
    replace: false,
  });
  state = applySynthesisChunk(state, {
    section: "2. Memory Bandwidth",
    chunk: "Bandwidth details.",
    replace: false,
  });

  const md = assembleReportMarkdown({
    topic: "FlashAttention-3 vs PagedAttention",
    outline,
    state,
  });

  assert.equal(
    md,
    [
      "# FlashAttention-3 vs PagedAttention",
      "## 1. Architecture\n\nOverview text continued.",
      "## 2. Memory Bandwidth\n\nBandwidth details.",
      "## 3. Latency\n\nLatency details.",
    ].join("\n\n")
  );
});

test("replaces revised section in-place without duplicating headings", () => {
  const outline = ["1. Intro", "2. Bottlenecks", "3. Benchmarks"];
  let state = createEmptySectionDraftState();

  state = applySynthesisChunk(state, { section: "1. Intro", chunk: "Intro v0.", replace: false });
  state = applySynthesisChunk(state, { section: "2. Bottlenecks", chunk: "Old v0.", replace: false });
  state = applySynthesisChunk(state, { section: "3. Benchmarks", chunk: "Bench v0.", replace: false });

  // First revised chunk for section 2 overwrites old draft in-place
  state = applySynthesisChunk(state, { section: "2. Bottlenecks", chunk: "Revised ", replace: true });
  state = applySynthesisChunk(state, { section: "2. Bottlenecks", chunk: "v1.", replace: false });

  const md = assembleReportMarkdown({ topic: "GPU Analysis", outline, state });

  assert.equal(
    md,
    [
      "# GPU Analysis",
      "## 1. Intro\n\nIntro v0.",
      "## 2. Bottlenecks\n\nRevised v1.",
      "## 3. Benchmarks\n\nBench v0.",
    ].join("\n\n")
  );
  assert.equal(md.match(/## 2\. Bottlenecks/g)?.length, 1);
  assert.ok(!md.includes("Old v0."));
});

test("avoids duplicate heading if draft already starts with H2 heading and preserves extra sections", () => {
  const outline = ["1. Intro"];
  let state = createEmptySectionDraftState();

  state = applySynthesisChunk(state, {
    section: "1. Intro",
    chunk: "## 1. Intro\n\nBody text.",
    replace: false,
  });
  state = applySynthesisChunk(state, {
    section: "Appendix",
    chunk: "Extra notes.",
    replace: false,
  });

  const md = assembleReportMarkdown({ topic: "Test", outline, state });
  assert.equal(
    md,
    ["# Test", "## 1. Intro\n\nBody text.", "## Appendix\n\nExtra notes."].join("\n\n")
  );
});

test("preserves H2 section heading when draft begins with H3 subsection", () => {
  const outline = ["1. Latency"];
  let state = createEmptySectionDraftState();
  state = applySynthesisChunk(state, {
    section: "1. Latency",
    chunk: "### 1.1 Memory Access\n\nDetails.",
    replace: false,
  });

  const md = assembleReportMarkdown({ topic: "GPU Study", outline, state });
  assert.equal(
    md,
    ["# GPU Study", "## 1. Latency\n\n### 1.1 Memory Access\n\nDetails."].join("\n\n")
  );
});

test("mergeChunkPreviewMap deduplicates URLs into sequential citation numbers and indexes 8-char prefixes", () => {
  const map1 = mergeChunkPreviewMap({}, [
    {
      chunk_id: "47a0f453ae05",
      title: "FlashAttention-3",
      url: "https://arxiv.org/html/2407.08608v2",
      snippet: "Snippet A",
    },
    {
      chunk_id: "b68cf5c56abd",
      title: "FlashAttention-3",
      url: "https://arxiv.org/html/2407.08608v2/",
      snippet: "Snippet B",
    },
    {
      chunk_id: "a5f41c3428f2",
      title: "OpenLM",
      url: "https://openlm.ai/flashattention-3/",
      snippet: "Snippet C",
    },
  ]);

  assert.equal(map1["47a0f453ae05"].number, "1");
  assert.equal(map1["47a0f453"].number, "1");
  assert.equal(map1["b68cf5c56abd"].number, "1");
  assert.equal(map1["a5f41c3428f2"].number, "2");
});

test("prepends H2 heading when draft starts with H3 subsection or hashtag", () => {
  const outline = ["1. Architecture", "2. Notes"];
  let state = createEmptySectionDraftState();

  state = applySynthesisChunk(state, {
    section: "1. Architecture",
    chunk: "### 1.1 Overview\n\nBody text.",
    replace: false,
  });
  state = applySynthesisChunk(state, {
    section: "2. Notes",
    chunk: "#1 observation.",
    replace: false,
  });

  const md = assembleReportMarkdown({ topic: "Test", outline, state });
  assert.equal(
    md,
    [
      "# Test",
      "## 1. Architecture\n\n### 1.1 Overview\n\nBody text.",
      "## 2. Notes\n\n#1 observation.",
    ].join("\n\n")
  );
});
