import test from "node:test";
import assert from "node:assert/strict";
import { remarkCitations, type MdastNode } from "./remark-citations";

test("remarkCitations transforms both numeric [1] and streaming [^chunk_id] markers while skipping code blocks", () => {
  const tree: MdastNode = {
    type: "root",
    children: [
      {
        type: "paragraph",
        children: [
          {
            type: "text",
            value: "FA-3 speeds up attention [^47a0f453ae05] and beats baseline [2].",
          },
          {
            type: "inlineCode",
            children: [{ type: "text", value: "[^ignored_in_code] [99]" }],
          },
        ],
      },
    ],
  };

  remarkCitations()(tree);
  const paraChildren = tree.children![0].children!;

  assert.equal(paraChildren[0].type, "text");
  assert.equal(paraChildren[0].value, "FA-3 speeds up attention ");
  assert.equal(paraChildren[1].type, "citation");
  assert.deepEqual(paraChildren[1].data?.hProperties, { "data-chunk-id": "47a0f453ae05" });
  assert.equal(paraChildren[2].type, "text");
  assert.equal(paraChildren[2].value, " and beats baseline ");
  assert.equal(paraChildren[3].type, "citation");
  assert.deepEqual(paraChildren[3].data?.hProperties, { "data-citation-id": "2" });
  assert.equal(paraChildren[4].type, "text");
  assert.equal(paraChildren[4].value, ".");
  assert.equal(paraChildren[5].type, "inlineCode");
  assert.equal(paraChildren[5].children![0].value, "[^ignored_in_code] [99]");
});
