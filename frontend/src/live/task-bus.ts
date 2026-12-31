/**
 * The connection between the voice (foreground) and the work handed to somebody else (background): an existing
 * agent, or one engine request for one thing. It is not an agent: it hands over, keeps the list, shows what comes
 * back and carries the person's answer. No React and no network of its own.
 */

/**
 * "search", "picture" and "helper" (a local model thinks about a hard question) are one engine request each; "agent"
 * is an agent session through the console.
 */
export type TaskKind = "search" | "picture" | "agent" | "helper";
export type TaskState =
  | "queued"
  | "running"
  | "waiting"
  | "cancelling"
  | "done"
  | "failed"
  | "cancelled";

export interface TaskQuestion {
  id: string;
  title: string;
  /** The approval step alone, without the card's task and project context. */
  step?: string;
  detail?: string;
  /** When it was put on screen: a press in the first moment after does not count. */
  askedAt?: number;
}

export interface Task {
  id: string;
  kind: TaskKind;
  title: string;
  instructions: string;
  state: TaskState;
  progress: string[];
  result?: string;
  /** Pictures made, as data URIs. Kept while the page is open, not across a reload. */
  images?: string[];
  /** Why it failed; "reload" when the page was loaded again while it ran. */
  error?: string;
  question?: TaskQuestion;
  createdAt: number;
  updatedAt: number;
  /** The voice has been given its latest result or question. */
  told: boolean;
}

export interface ExecutorInput {
  task: Task;
  /** The instructions, or what was said as a follow-up. */
  message: string;
  /** The conversation so far, for the worker to understand what is meant. */
  context: readonly { role: "user" | "assistant"; text: string }[];
  /** What this executor kept from the task's earlier run. */
  memory: unknown;
}

export interface ExecutorIO {
  progress(line: string): void;
  /** Ask the person. Only a press on the screen answers. */
  ask(question: TaskQuestion): Promise<boolean>;
  signal: AbortSignal;
}

export interface Executor {
  run(
    input: ExecutorInput,
    io: ExecutorIO,
  ): Promise<{ text: string; images?: string[]; memory?: unknown }>;
}

export type News = "result" | "question" | "failed";

export interface TaskStore {
  load(): string | null;
  save(text: string): void;
}

/** One local GPU: one at a time, the rest wait. */
export const MAX_RUNNING = 1;
/** No answer in this time means no. */
export const APPROVAL_MS = 5 * 60_000;
const KEPT = 20;
const KEPT_LINES = 8;
const ACTIVE: readonly TaskState[] = [
  "queued",
  "running",
  "waiting",
  "cancelling",
];
export const isActive = (task: Task) => ACTIVE.includes(task.state);

interface Live {
  abort: AbortController;
  answer?: (allow: boolean) => void;
}

export class TaskBus {
  private tasks: Task[] = [];
  private executors: Partial<Record<TaskKind, Executor>>;
  private store: TaskStore | null;
  private now: () => number;
  private live = new Map<string, Live>();
  private memory = new Map<string, unknown>();
  private waiting = new Map<
    string,
    { message: string; context: ExecutorInput["context"] }[]
  >();
  private listeners = new Set<() => void>();
  private news = new Set<(task: Task, news: News) => void>();
  private count = 0;

  constructor(
    executors: Partial<Record<TaskKind, Executor>>,
    store: TaskStore | null = null,
    now: () => number = Date.now,
  ) {
    this.executors = executors;
    this.store = store;
    this.now = now;
    this.restore();
  }

  private restore() {
    try {
      const kept = JSON.parse(this.store?.load() ?? "[]") as Task[];
      if (!Array.isArray(kept)) return;
      this.tasks = kept.map((task) =>
        isActive(task)
          ? {
              ...task,
              state: "failed" as const,
              error: "reload",
              question: undefined,
              told: false,
            }
          : task,
      );
      this.count = Math.max(
        0,
        ...this.tasks.map((t) => Number(t.id.slice(1)) || 0),
      );
    } catch {
      this.tasks = [];
    }
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  };
  getSnapshot = (): readonly Task[] => this.tasks;

  onNews(listener: (task: Task, news: News) => void) {
    this.news.add(listener);
    return () => void this.news.delete(listener);
  }

  get(id: string) {
    return this.tasks.find((t) => t.id === id);
  }

  has(kind: TaskKind) {
    return !!this.executors[kind];
  }

  /** What can be handed over now. */
  kinds(): TaskKind[] {
    return (["agent", "helper", "search", "picture"] as const).filter((k) =>
      this.has(k),
    );
  }

  private emit() {
    try {
      this.store?.save(
        JSON.stringify(
          this.tasks.map(({ images: _, ...task }) => ({
            ...task,
            result: task.result?.slice(0, 4000),
          })),
        ),
      );
    } catch {
      /* a full or closed storage: the list lasts as long as the page */
    }
    this.listeners.forEach((l) => l());
  }

  private change(id: string, patch: Partial<Task>) {
    this.tasks = this.tasks.map((t) =>
      t.id === id ? { ...t, ...patch, updatedAt: this.now() } : t,
    );
    this.emit();
  }

  private tell(id: string, news: News) {
    const task = this.get(id);
    if (task) this.news.forEach((l) => l(task, news));
  }

  told(id: string) {
    if (this.get(id)?.told === false) this.change(id, { told: true });
  }

  delegate(input: {
    title: string;
    instructions: string;
    kind?: TaskKind;
    context?: ExecutorInput["context"];
  }): Task {
    const kind = input.kind ?? "search";
    const task: Task = {
      id: `t${++this.count}`,
      kind,
      title: input.title.trim() || input.instructions.trim().slice(0, 60),
      instructions: input.instructions.trim() || input.title.trim(),
      state: "queued",
      progress: [],
      createdAt: this.now(),
      updatedAt: this.now(),
      told: true,
    };
    // the oldest finished ones make room
    const finished = this.tasks.filter((t) => !isActive(t));
    const drop = new Set(
      finished
        .slice(0, Math.max(0, this.tasks.length + 1 - KEPT))
        .map((t) => t.id),
    );
    this.tasks = [...this.tasks.filter((t) => !drop.has(t.id)), task];
    this.waiting.set(task.id, [
      { message: task.instructions, context: input.context ?? [] },
    ]);
    this.emit();
    this.pump();
    return task;
  }

  /** More to do for a task: run after what it is doing now. False for a task that is gone or was stopped. */
  followUp(
    id: string,
    message: string,
    context: ExecutorInput["context"] = [],
  ): boolean {
    const task = this.get(id);
    if (
      !task ||
      task.state === "cancelled" ||
      task.state === "cancelling" ||
      !message.trim()
    )
      return false;
    this.waiting.set(id, [
      ...(this.waiting.get(id) ?? []),
      { message: message.trim(), context },
    ]);
    if (!this.live.has(id))
      this.change(id, { state: "queued", error: undefined });
    this.pump();
    return true;
  }

  /** Stop a task. One that runs is "cancelling" until its executor has confirmed that it stopped. */
  cancel(id: string): boolean {
    const task = this.get(id);
    if (!task || !isActive(task) || task.state === "cancelling") return false;
    this.waiting.delete(id);
    const live = this.live.get(id);
    this.change(id, {
      state: live ? "cancelling" : "cancelled",
      question: undefined,
      told: true,
    });
    live?.answer?.(false);
    live?.abort.abort();
    this.pump();
    return true;
  }

  /** The person's answer to a question, from a button. */
  answer(id: string, questionId: string, allow: boolean) {
    const task = this.get(id);
    const live = this.live.get(id);
    if (!live?.answer || task?.question?.id !== questionId) return;
    const reply = live.answer;
    live.answer = undefined;
    this.change(id, { state: "running", question: undefined, told: true });
    reply(allow);
  }

  remove(id: string) {
    const task = this.get(id);
    if (!task || isActive(task)) return;
    this.tasks = this.tasks.filter((t) => t.id !== id);
    this.memory.delete(id);
    this.emit();
  }

  private pump() {
    for (const task of this.tasks) {
      if (this.live.size >= MAX_RUNNING) return;
      if (this.live.has(task.id) || !this.waiting.get(task.id)?.length)
        continue;
      void this.run(task.id);
    }
  }

  private async run(id: string) {
    const task = this.get(id);
    const next = this.waiting.get(id)?.shift();
    if (!task || !next) return;
    const executor = this.executors[task.kind];
    const live: Live = { abort: new AbortController() };
    this.live.set(id, live);
    this.change(id, { state: "running", error: undefined });
    const mine = () => this.live.get(id) === live;
    try {
      if (!executor) throw new Error("unavailable");
      const done = await executor.run(
        {
          task,
          message: next.message,
          context: next.context,
          memory: this.memory.get(id),
        },
        {
          signal: live.abort.signal,
          progress: (line) => {
            const lines = this.get(id)?.progress ?? [];
            if (mine() && line && lines.at(-1) !== line)
              this.change(id, {
                progress: [...lines, line].slice(-KEPT_LINES),
              });
          },
          ask: (question) =>
            new Promise<boolean>((resolve) => {
              if (!mine() || live.abort.signal.aborted) return resolve(false);
              const timer = setTimeout(
                () => this.answer(id, question.id, false),
                APPROVAL_MS,
              );
              live.answer = (allow) => {
                clearTimeout(timer);
                resolve(allow);
              };
              this.change(id, {
                state: "waiting",
                question: { ...question, askedAt: this.now() },
                told: false,
              });
              this.tell(id, "question");
            }),
        },
      );
      if (!mine()) return;
      this.memory.set(id, done.memory);
      const more = !!this.waiting.get(id)?.length;
      this.live.delete(id);
      this.change(id, {
        state: more ? "queued" : "done",
        result: done.text,
        images: done.images ?? this.get(id)?.images,
        question: undefined,
        told: more,
      });
      if (!more) this.tell(id, "result");
    } catch (e) {
      if (!mine()) return;
      this.live.delete(id);
      this.waiting.delete(id);
      // the executor has stopped, as asked
      if (
        live.abort.signal.aborted &&
        (e as { name?: string } | null)?.name === "AbortError"
      ) {
        this.change(id, { state: "cancelled", question: undefined });
        return this.pump();
      }
      this.change(id, {
        state: "failed",
        error: e instanceof Error ? e.message : String(e),
        question: undefined,
        told: false,
      });
      this.tell(id, "failed");
    }
    this.pump();
  }
}
