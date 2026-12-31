import assert from "node:assert/strict";
import test from "node:test";
import { spokenText } from "../src/use-read-aloud.ts";

test("a reply is read without its marks and its code", () => {
  assert.equal(
    spokenText(
      "# Title\n\n- **one** [link](https://x.y)\n\n```js\nlet a\n```\n\nend",
    ),
    "Title\none link\nend",
  );
});
