import assert from "node:assert/strict";
import test, { mock } from "node:test";
import {
  APPROVAL_MS,
  MAX_RUNNING,
  TaskBus,
  type Executor,
  type ExecutorIO,
  type ExecutorInput,
  type Task,
} from "../src/live/task-bus.ts";
import { loadStudioMessages } from "../src/i18n/index.ts";
import { newsText, taskTools } from "../src/live/task-tools.ts";
import { helperExecutor } from "../src/live/helper-executor.ts";

const tick = () => new Promise((done) => setImmediate(done));

/** An executor whose runs end when the test says. */
function worker() {
  const runs: {
    input: ExecutorInput;
    io: ExecutorIO;
    end(text: string): void;
    fail(message: string, name?: string): void;
  }[] = [];
  const executor: Executor = {
    run: (input, io) =>
      new Promise((resolve, reject) => {
        runs.push({
          input,
          io,
          end: (text) => resolve({ text, memory: text }),
          fail: (message, name = "Error") =>
            reject(Object.assign(new Error(message), { name })),
        });
      }),
  };
  return { runs, executor };
}

const memoryStore = (text: string | null = null) => ({
  text,
  load() {
    return this.text;
  },
  save(next: string) {
    this.text = next;
  },
});

test("a delegation returns at once; only so many run, the rest wait their turn", async () => {
  const w = worker();
  const bus = new TaskBus({ search: w.executor });
  const news: string[] = [];
  bus.onNews((task, kind) => news.push(`${task.id}:${kind}`));
  for (let i = 0; i <= MAX_RUNNING + 1; i++)
    bus.delegate({ title: `job ${i}`, instructions: "do it" });
  assert.deepEqual(
    bus.getSnapshot().map((t) => t.state),
    ["running", "queued", "queued"],
  );
  w.runs[0].io.progress("searching");
  assert.deepEqual(bus.get("t1")!.progress, ["searching"]);
  w.runs[0].end("found it");
  await tick();
  assert.equal(bus.get("t1")!.state, "done");
  assert.equal(bus.get("t1")!.result, "found it");
  assert.equal(bus.get("t1")!.told, false);
  assert.equal(bus.get("t2")!.state, "running");
  assert.deepEqual(news, ["t1:result"]);
  bus.told("t1");
  assert.equal(bus.get("t1")!.told, true);
});

test("a follow-up runs after the current run, with what the task kept", async () => {
  const w = worker();
  const bus = new TaskBus({ search: w.executor });
  bus.delegate({ title: "a", instructions: "first" });
  assert.equal(bus.followUp("t1", "and more"), true);
  w.runs[0].end("one");
  await tick();
  assert.equal(w.runs[1].input.message, "and more");
  assert.equal(w.runs[1].input.memory, "one");
  w.runs[1].end("two");
  await tick();
  assert.equal(bus.get("t1")!.result, "two");
  assert.equal(bus.followUp("t9", "x"), false);
});

test("a question waits for the person's button, and stopping a task refuses it", async () => {
  const w = worker();
  const bus = new TaskBus({ search: w.executor });
  bus.delegate({ title: "a", instructions: "x" });
  const answer = w.runs[0].io.ask({ id: "q1", title: "rm -rf build" });
  assert.equal(bus.get("t1")!.state, "waiting");
  bus.answer("t1", "another", true); // a stale button
  assert.equal(bus.get("t1")!.state, "waiting");
  bus.answer("t1", "q1", true);
  assert.equal(await answer, true);
  const again = w.runs[0].io.ask({ id: "q2", title: "push" });
  assert.equal(bus.cancel("t1"), true);
  assert.equal(await again, false);
  assert.equal(w.runs[0].io.signal.aborted, true);
  // not stopped until the executor says so
  assert.equal(bus.get("t1")!.state, "cancelling");
  w.runs[0].fail("", "AbortError");
  await tick();
  assert.equal(bus.get("t1")!.state, "cancelled");
});

test("no answer in time means no", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const w = worker();
    const bus = new TaskBus({ search: w.executor });
    bus.delegate({ title: "a", instructions: "x" });
    const answer = w.runs[0].io.ask({ id: "q", title: "x" });
    mock.timers.tick(APPROVAL_MS);
    assert.equal(await answer, false);
  } finally {
    mock.timers.reset();
  }
});

test("a reload keeps the list and says what it cut off", async () => {
  const store = memoryStore();
  const w = worker();
  const bus = new TaskBus({ search: w.executor }, store);
  bus.delegate({ title: "done one", instructions: "x" });
  bus.delegate({ title: "running one", instructions: "y" });
  w.runs[0].end("ok");
  await tick();
  const after = new TaskBus({ search: worker().executor }, store);
  assert.deepEqual(
    after.getSnapshot().map((t) => [t.state, t.error]),
    [
      ["done", undefined],
      ["failed", "reload"],
    ],
  );
  assert.equal(after.delegate({ title: "n", instructions: "z" }).id, "t3");
});

test("the tools offer no way to approve, and delegate returns started", async () => {
  const w = worker();
  const bus = new TaskBus({ search: w.executor });
  const tools = taskTools({
    bus,
    context: () => [{ role: "user", text: "hello" }],
    look: () => false,
    offerPage: () => {},
    handed: new Map(),
    turns: () => 1,
  });
  assert.ok(!tools.some((t) => /approv|allow|answer/.test(t.name)));
  const call = (name: string, args: Record<string, unknown>) =>
    tools.find((t) => t.name === name)!.run(args);
  assert.deepEqual(
    JSON.parse(await call("delegate_task", { request: "look it up" })),
    { task_id: "t1", status: "started" },
  );
  assert.equal(w.runs[0].input.context[0].text, "hello");
  assert.match(await call("task_status", {}), /running/);
  assert.match(await call("look_at_screen", {}), /nothing is shared/);
  assert.match(await call("cancel_task", { task_id: "t1" }), /stopped/);
  w.runs[0].io.ask({ id: "q", title: "x" });
});

test("the voice is told in plain words what a task waits for, and that nothing is done yet", async () => {
  await loadStudioMessages();
  const title = "count the files";
  const task = {
    id: "t1",
    title,
    question: { id: "q", title: `${title}: ls -la (/Users/me/Projects)` },
  } as unknown as Task;
  const said = newsText(task, "question");
  // the step alone: the title came twice and the folder with it, and the model said the work was ready (12-31)
  assert.match(said, /^\[Task t1/);
  assert.match(said, /ls -la/);
  assert.doesNotMatch(said, /count the files|Projects/);
  assert.match(
    newsText({ ...task, result: "3 files" } as Task, "result"),
    /count the files[^]*\n3 files$/,
  );
});

test("the same thing is not handed over again until the person speaks", async () => {
  const w = worker();
  const bus = new TaskBus({ picture: w.executor });
  let turns = 1;
  const delegate = taskTools({
    bus,
    context: () => [],
    look: () => false,
    offerPage: () => {},
    handed: new Map(),
    turns: () => turns,
  }).find((t) => t.name === "delegate_task")!;
  const ask = async (request: string) =>
    JSON.parse(await delegate.run({ request })) as Record<string, string>;
  assert.equal((await ask("Draw a red fox in the snow")).status, "started");
  assert.match((await ask("draw a red fox in the snow.")).error, /already/);
  w.runs[0].fail("No picture was made.");
  await tick();
  const again = await ask("Draw a red fox in snow");
  assert.match(again.error, /already/);
  assert.equal(again.why_it_failed, "No picture was made.");
  assert.equal(bus.getSnapshot().length, 1);
  turns = 2; // "try again"
  assert.equal((await ask("Draw a red fox in the snow")).status, "started");
  assert.equal((await ask("Draw a blue boat on a lake")).status, "started");
});

test("the hand-over says that the task hears none of the talk", () => {
  const bus = new TaskBus({ search: worker().executor });
  const tool = taskTools({
    bus,
    context: () => [],
    look: () => false,
    handed: new Map(),
    offerPage: () => {},
    turns: () => 0,
  }).find((t) => t.name === "delegate_task")!;
  assert.match(tool.description, /hears none of this talk/);
});

test("a local helper gets the whole request in one call, and its answer is the task's result", async () => {
  const sent: any[] = [];
  const was = globalThis.fetch;
  globalThis.fetch = (async (url: string, init: RequestInit) => {
    sent.push({ url: String(url), body: JSON.parse(String(init.body)) });
    return new Response(
      JSON.stringify({ choices: [{ message: { content: " forty-two " } }] }),
      { headers: { "Content-Type": "application/json" } },
    );
  }) as typeof fetch;
  try {
    const helper = helperExecutor(
      () => ({ baseUrl: "http://engine", token: "" }) as never,
      () => ({ helper: "big-model" }),
      () => ({ working: "", noAnswer: "no answer" }) as never,
    );
    const bus = new TaskBus({ helper });
    const task = bus.delegate({
      title: "q",
      instructions: "What is six times seven?",
      kind: "helper",
      context: [{ role: "user", text: "we were counting" }],
    });
    for (let i = 0; i < 20 && bus.get(task.id)!.state !== "done"; i++)
      await tick();
    assert.equal(bus.get(task.id)!.result, "forty-two");
    assert.match(sent[0].url, /\/v1\/chat\/completions$/);
    assert.equal(sent[0].body.model, "big-model");
    assert.match(sent[0].body.messages[0].content, /six times seven/);
    assert.match(sent[0].body.messages[0].content, /we were counting/);
  } finally {
    globalThis.fetch = was;
  }
});

test("spoken approvals keep command parentheses but omit a project with parentheses", async () => {
  await loadStudioMessages();
  const task = {
    id: "t1",
    title: "count files",
    question: {
      id: "q",
      title: "count files: echo (hello) (/tmp/project (copy))",
      step: "echo (hello)",
    },
  } as unknown as Task;
  const said = newsText(task, "question");
  assert.match(said, /echo \(hello\)/);
  assert.doesNotMatch(said, /\/tmp|project|copy/);
});
