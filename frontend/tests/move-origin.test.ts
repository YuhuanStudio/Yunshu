import assert from "node:assert/strict";
import { test } from "node:test";
import { secureAddress, settled, trustedFrom } from "../src/move-origin.ts";

const at = (href: string) => new URL(href) as unknown as Location;

test("the same page over HTTPS, which knows where it was opened from", () => {
  assert.equal(
    secureAddress(19000, at("http://192.0.2.5:18999/console/#/playground")),
    "https://192.0.2.5:19000/console/?from=http%3A%2F%2F192.0.2.5%3A18999#/playground",
  );
});

test("only the plain side of the very same host hands anything over", () => {
  const here = at("https://192.0.2.5:19000/console/");
  assert.equal(
    trustedFrom("http://192.0.2.5:18999", here),
    "http://192.0.2.5:18999",
  );
  for (const other of [
    null,
    "",
    "http://192.0.2.6:18999",
    "http://192.0.2.5.example.com",
    "https://192.0.2.5:18999",
    "http://192.0.2.5:18999/console/",
    "javascript:alert(1)",
  ])
    assert.equal(trustedFrom(other, here), null, String(other));
  assert.equal(
    trustedFrom("http://192.0.2.5:18999", at("http://192.0.2.5:19000/")),
    null,
  );
});

test("settings move under the new address; what is there already stays", () => {
  const from = "http://a:1",
    to = "https://a:2";
  assert.deepEqual(
    settled(
      {
        "yunshu.notes": "n",
        "yunshu.default:http://a:1": '{"u":"http://a:1/v1"}',
        "yunshu.console.theme": "dark",
        other: "x",
      },
      from,
      to,
      (k) => k === "yunshu.console.theme",
    ),
    [
      ["yunshu.notes", "n"],
      ["yunshu.default:https://a:2", '{"u":"https://a:2/v1"}'],
    ],
  );
});
