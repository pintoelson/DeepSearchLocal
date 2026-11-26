import type { ChunkPreviewItem, CitationMap } from "./types";

export interface SectionDraftState {
  sections: Record<string, string>;
  fallbackOrder: string[];
  preamble: string;
}

export interface SynthesisChunkUpdate {
  chunk: string;
  section?: string | null;
  replace?: boolean;
}

export function createEmptySectionDraftState(): SectionDraftState {
  return {
    sections: {},
    fallbackOrder: [],
    preamble: "",
  };
}

/**
 * Apply an incremental or replacement token batch to the live section draft map.
 */
export function applySynthesisChunk(
  state: SectionDraftState,
  update: SynthesisChunkUpdate
): SectionDraftState {
  const { chunk, section, replace = false } = update;
  if (!chunk) {
    return state;
  }

  if (!section) {
    return {
      ...state,
      preamble: replace ? chunk : state.preamble + chunk,
    };
  }

  const hasSection = Object.prototype.hasOwnProperty.call(state.sections, section);
  const nextOrder = hasSection ? state.fallbackOrder : [...state.fallbackOrder, section];
  const nextBody = replace ? chunk : (state.sections[section] ?? "") + chunk;

  return {
    ...state,
    fallbackOrder: nextOrder,
    sections: {
      ...state.sections,
      [section]: nextBody,
    },
  };
}

function formatSectionMarkdown(title: string, body: string): string {
  const trimmed = body.trim();
  if (!trimmed) {
    return "";
  }
  if (/^##(?!#)\s+/.test(trimmed)) {
    return trimmed;
  }
  return `## ${title}\n\n${trimmed}`;
}

/**
 * Assemble live report Markdown in outline order with a top-level topic heading,
 * matching the layout produced by the backend compiler_node.
 */
export function assembleReportMarkdown(params: {
  topic: string;
  outline: string[];
  state: SectionDraftState;
}): string {
  const { topic, outline, state } = params;
  const orderedTitles: string[] = [];
  const seen = new Set<string>();

  for (const title of outline) {
    if (Object.prototype.hasOwnProperty.call(state.sections, title) && !seen.has(title)) {
      orderedTitles.push(title);
      seen.add(title);
    }
  }
  for (const title of state.fallbackOrder) {
    if (Object.prototype.hasOwnProperty.call(state.sections, title) && !seen.has(title)) {
      orderedTitles.push(title);
      seen.add(title);
    }
  }

  const blocks: string[] = [];
  const trimmedPreamble = state.preamble.trim();
  if (trimmedPreamble) {
    blocks.push(trimmedPreamble);
  }
  for (const title of orderedTitles) {
    const formatted = formatSectionMarkdown(title, state.sections[title] ?? "");
    if (formatted) {
      blocks.push(formatted);
    }
  }

  if (blocks.length === 0) {
    return "";
  }

  const cleanTopic = topic.trim();
  const header = cleanTopic ? `# ${cleanTopic}\n\n` : "";
  return header + blocks.join("\n\n");
}

function canonicalizePreviewUrl(url: string): string {
  const cleaned = url.trim();
  if (!cleaned) return "";
  try {
    const parsed = new URL(cleaned);
    parsed.hash = "";
    const path = parsed.pathname.replace(/\/+$/, "");
    return `${parsed.protocol.toLowerCase()}//${parsed.host.toLowerCase()}${path}${parsed.search}`;
  } catch {
    return cleaned.replace(/\/+$/, "");
  }
}

/**
 * Merge streaming chunk_preview payloads into a live CitationMap keyed by chunk_id
 * (and 8-char prefix), assigning sequential URL-deduplicated citation numbers.
 */
export function mergeChunkPreviewMap(
  prev: CitationMap,
  items: ChunkPreviewItem[]
): CitationMap {
  if (!items.length) return prev;

  const next: CitationMap = { ...prev };
  const urlToNumber = new Map<string, string>();
  let maxNum = 0;

  for (const entry of Object.values(prev)) {
    const numVal = Number.parseInt(entry.number, 10);
    if (Number.isFinite(numVal) && numVal > maxNum) {
      maxNum = numVal;
    }
    const canon = canonicalizePreviewUrl(entry.url);
    if (canon && !urlToNumber.has(canon)) {
      urlToNumber.set(canon, entry.number);
    }
  }

  for (const item of items) {
    const cid = item.chunk_id?.trim();
    if (!cid) continue;

    const existing = next[cid];
    if (existing) continue;

    const canon = canonicalizePreviewUrl(item.url || "");
    let assignedNum = canon ? urlToNumber.get(canon) : undefined;
    if (!assignedNum) {
      maxNum += 1;
      assignedNum = String(maxNum);
      if (canon) {
        urlToNumber.set(canon, assignedNum);
      }
    }

    const meta = {
      number: assignedNum,
      title: item.title || "Web Source",
      url: item.url || "",
      chunk_id: cid,
      snippet: item.snippet || "",
    };
    next[cid] = meta;
    if (cid.length >= 8 && !next[cid.slice(0, 8)]) {
      next[cid.slice(0, 8)] = meta;
    }
  }

  return next;
}
