import { expect, test } from "@playwright/test";
import { waitingEngine } from "./support/waits-fixture";

test("backup previews additions and replacements and restores without keys", async ({
  page,
}) => {
  await waitingEngine(page);
  await page.goto("/console/#/settings/connection");
  await page.evaluate(async () => {
    const request = indexedDB.open("yunshu-playground", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("library");
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const tx = db.transaction("library", "readwrite");
    tx.objectStore("library").put(
      {
        id: "old",
        name: "Before",
        system: "",
        temperature: 0.7,
        maxTokens: null,
        thinking: "auto",
        format: "text",
        model: "m",
      },
      `${location.origin}\np\nold`,
    );
    tx.objectStore("library").put(
      {
        id: "other",
        name: "Other service",
        system: "",
        temperature: 0.7,
        maxTokens: null,
        thinking: "auto",
        format: "text",
        model: "m",
      },
      "http://other.example\np\nother",
    );
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
    localStorage.setItem(
      `yunshu.console.playground:${location.origin}`,
      JSON.stringify({
        history: [],
        presets: [
          {
            id: "legacy",
            name: "Legacy preset",
            system: "",
            temperature: 0.7,
            maxTokens: null,
            thinking: "auto",
            format: "text",
            model: "m",
          },
        ],
      }),
    );
    localStorage.setItem("secret-test", "secret-value");
  });
  const backup = {
    schema: 1,
    kind: "yunshu.playground",
    history: [],
    presets: [
      {
        id: "old",
        name: "Replacement",
        system: "",
        temperature: 0.7,
        maxTokens: null,
        thinking: "auto",
        format: "text",
        model: "m",
      },
      {
        id: "new",
        name: "New preset",
        system: "",
        temperature: 0.7,
        maxTokens: null,
        thinking: "auto",
        format: "text",
        model: "m",
      },
    ],
    modelDefaults: {},
  };
  await page
    .getByTestId("settings-dialog")
    .locator('input[type="file"]')
    .setInputFiles({
      name: "backup.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify(backup)),
    });
  await expect(page.getByText("將新增 1 項，取代 1 項。")).toBeVisible();
  // each item stands in a row with what happens to it
  await expect(
    page.getByRole("listitem").filter({ hasText: "Replacement" }),
  ).toContainText("取代");
  await page.getByRole("button", { name: "還原", exact: true }).click();
  await expect(page.getByText("已還原備份。")).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "下載", exact: true }).click();
  const file = await download;
  const stream = await file.createReadStream();
  const chunks: Buffer[] = [];
  for await (const chunk of stream) chunks.push(Buffer.from(chunk));
  const text = Buffer.concat(chunks).toString();
  expect(text).toContain("Replacement");
  expect(text).toContain("New preset");
  expect(text).toContain("Other service");
  expect(text).toContain("Legacy preset");
  expect(text).toContain("http://other.example");
  expect(text).not.toContain("secret-value");
  await page
    .getByTestId("settings-dialog")
    .locator('input[type="file"]')
    .setInputFiles({
      name: "roundtrip.json",
      mimeType: "application/json",
      buffer: Buffer.from(text),
    });
  await expect(page.getByText(/Other service/)).toBeVisible();
  await expect(page.getByText("將新增 0 項，取代 4 項。")).toBeVisible();
});
