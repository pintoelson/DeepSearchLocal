export interface MdastNode {
  type: string;
  value?: string;
  children?: MdastNode[];
  data?: Record<string, unknown>;
}

const SKIP_CITATION_PARENTS = new Set([
  "code",
  "inlineCode",
  "link",
  "linkReference",
  "definition",
]);

/**
 * Custom remark plugin transforming `[1]` and streaming `[^chunk_id]` markers
 * inside Markdown text nodes into interactive citation `<span>` elements.
 */
export function remarkCitations() {
  const CITATION_REGEX = /\[(?:\^([a-zA-Z0-9_-]+)|(\d+))\]/g;

  function visit(node: MdastNode, parentType?: string) {
    if (!node.children || SKIP_CITATION_PARENTS.has(node.type)) {
      return;
    }

    const nextChildren: MdastNode[] = [];
    for (const child of node.children) {
      if (
        child.type === "text" &&
        typeof child.value === "string" &&
        !SKIP_CITATION_PARENTS.has(parentType || "")
      ) {
        const text = child.value;
        CITATION_REGEX.lastIndex = 0;
        let lastIndex = 0;
        let match: RegExpExecArray | null;
        let matchedAny = false;

        while ((match = CITATION_REGEX.exec(text)) !== null) {
          matchedAny = true;
          if (match.index > lastIndex) {
            nextChildren.push({
              type: "text",
              value: text.slice(lastIndex, match.index),
            });
          }
          const chunkId = match[1];
          const numericId = match[2];
          nextChildren.push({
            type: "citation",
            data: {
              hName: "span",
              hProperties: chunkId
                ? { "data-chunk-id": chunkId }
                : { "data-citation-id": numericId },
            },
          });
          lastIndex = CITATION_REGEX.lastIndex;
        }

        if (matchedAny) {
          if (lastIndex < text.length) {
            nextChildren.push({
              type: "text",
              value: text.slice(lastIndex),
            });
          }
          continue;
        }
      }

      visit(child, node.type);
      nextChildren.push(child);
    }

    node.children = nextChildren;
  }

  return (tree: MdastNode) => {
    visit(tree);
  };
}
