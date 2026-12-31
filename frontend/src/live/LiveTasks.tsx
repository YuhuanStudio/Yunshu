import { useState, type FormEvent, type ReactNode } from "react";
import {
  Button,
  Dialog,
  DialogContent,
  DialogTitle,
  IconButton,
  Input,
  Pressable,
  SegmentedSelect,
} from "@yuhuanowo/yunui";
import { ToolCall } from "@yuhuanowo/yunui/ai";
import { Maximize2, Square, X } from "lucide-react";
import { t } from "../i18n/index.ts";
import { speechInTaiwan, useTaiwan } from "../zh-tw.ts";
import { isActive, type Task, type TaskBus, type TaskKind } from "./task-bus";

const STATUS = {
  queued: "running",
  running: "running",
  waiting: "approval",
  cancelling: "running",
  done: "success",
  failed: "error",
  cancelled: "warning",
} as const;

const labels = () => ({
  running: t("studio.live.task.state.running"),
  success: t("studio.live.task.state.done"),
  warning: t("studio.live.task.state.cancelled"),
  error: t("studio.live.task.state.failed"),
  approval: t("studio.live.task.state.waiting"),
  denied: t("studio.live.task.state.cancelled"),
  input: t("studio.live.task.detail"),
  output: t("studio.live.task.result"),
  allow: t("studio.live.task.allow"),
  deny: t("studio.live.task.deny"),
  copy: t("studio.live.task.copy"),
  copied: t("studio.live.task.copied"),
  copyFailed: t("studio.live.task.copyFailed"),
  showMore: t("studio.live.task.more"),
  showLess: t("studio.live.task.less"),
});

/** A press in the first moment after a card appears was aimed at something else. */
const SETTLE_MS = 700;

const failure = (task: Task) =>
  task.error === "reload" ? t("studio.live.task.reload") : task.error;

/** A task's words were spoken or written by a model: shown in the page's script. What is asked stays as it is. */
function InPageScript({
  task,
  children,
}: {
  task: Task;
  children: (task: Task) => ReactNode;
}) {
  const on = speechInTaiwan();
  const title = useTaiwan(task.title, on);
  const line = useTaiwan(task.progress.at(-1) ?? "", on);
  const result = useTaiwan(task.result ?? "", on);
  return children({
    ...task,
    title,
    progress: line ? [line] : task.progress,
    ...(task.result ? { result } : {}),
  });
}

/** The tasks handed over, newest first: what each is doing, a question to answer, stop and open. */
export function LiveTasks({
  bus,
  tasks,
}: {
  bus: TaskBus;
  tasks: readonly Task[];
}) {
  const [shown, setShown] = useState<string | null>(null);
  const open = tasks.find((x) => x.id === shown);
  const answer = (task: Task, allow: boolean) => {
    const question = task.question!;
    if (Date.now() - (question.askedAt ?? 0) >= SETTLE_MS)
      bus.answer(task.id, question.id, allow);
  };
  return (
    <>
      <ul
        className="m-0 flex list-none flex-col gap-3 p-0"
        data-testid="voice-tasks"
      >
        {[...tasks].reverse().map((asked) => (
          <InPageScript key={asked.id} task={asked}>
            {(task) => (
              <li
                key={task.id}
                data-testid="voice-task"
                data-state={task.state}
              >
                <ToolCall
                  // what is asked is the card's title: it is shown whole, and the card cannot be folded while it waits
                  title={task.question?.title ?? task.title}
                  status={STATUS[task.state]}
                  // i18n-keys: studio.live.task.state.
                  summary={
                    task.question
                      ? task.question.title.includes(task.title)
                        ? undefined
                        : task.title
                      : ((task.state === "running"
                          ? task.progress.at(-1)
                          : undefined) ??
                        // the card says the other states by itself
                        (task.state === "queued" || task.state === "cancelling"
                          ? t(`studio.live.task.state.${task.state}`)
                          : undefined))
                  }
                  reason={failure(task)}
                  input={task.question?.detail}
                  output={task.result}
                  key={`${task.id}:${task.state}`}
                  onApprove={
                    task.question ? () => answer(task, true) : undefined
                  }
                  onDeny={task.question ? () => answer(task, false) : undefined}
                  labels={labels()}
                />
                {/* what was made is the point of the task: as wide as the card, a press shows it whole */}
                {task.images?.map((src, i) => (
                  <Pressable
                    key={i}
                    className="mx-3 mt-2 block w-[calc(100%-1.5rem)] overflow-hidden rounded-xl"
                    aria-label={t("studio.live.task.open")}
                    onClick={() => setShown(task.id)}
                  >
                    <img
                      src={src}
                      alt={task.title}
                      className="block max-h-72 w-full object-cover"
                    />
                  </Pressable>
                ))}
                <div className="flex items-center justify-end gap-1 px-3 pt-1">
                  {(task.result || task.images?.length) && (
                    <IconButton
                      size="sm"
                      label={t("studio.live.task.open")}
                      icon={<Maximize2 />}
                      onClick={() => setShown(task.id)}
                    />
                  )}
                  {isActive(task) ? (
                    <Button
                      size="sm"
                      variant="ghost"
                      disabled={task.state === "cancelling"}
                      onClick={() => bus.cancel(task.id)}
                      data-testid="voice-task-stop"
                    >
                      <Square className="size-3.5" />
                      {t("studio.live.task.stop")}
                    </Button>
                  ) : (
                    <IconButton
                      size="sm"
                      label={t("studio.live.task.remove")}
                      icon={<X />}
                      onClick={() => bus.remove(task.id)}
                    />
                  )}
                </div>
              </li>
            )}
          </InPageScript>
        ))}
      </ul>
      {open && (
        <Dialog open onOpenChange={(next) => !next && setShown(null)}>
          <DialogContent
            aria-describedby={undefined}
            closeLabel={t("studio.live.close")}
            data-testid="voice-task-result"
          >
            <DialogTitle>{open.title}</DialogTitle>
            {open.images?.map((src, i) => (
              <img
                key={i}
                src={src}
                alt={open.title}
                className="w-full rounded-lg"
              />
            ))}
            <p className="m-0 text-sm whitespace-pre-wrap">{open.result}</p>
          </DialogContent>
        </Dialog>
      )}
    </>
  );
}

/** Hand something over by hand, without asking the model to decide. */
export function HandOver({
  initial,
  kinds,
  onSend,
}: {
  initial: string;
  kinds: readonly TaskKind[];
  onSend: (text: string, kind: TaskKind) => void;
}) {
  const [text, setText] = useState(initial);
  const [picked, setPicked] = useState<TaskKind | null>(null);
  const kind = picked && kinds.includes(picked) ? picked : kinds[0];
  if (!kind)
    return (
      <p
        className="text-muted-foreground m-0 text-xs"
        data-testid="voice-handover-none"
      >
        {t("studio.live.task.nothing")}
      </p>
    );
  return (
    <form
      className="flex w-full max-w-xl flex-wrap items-center gap-2"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        if (text.trim()) onSend(text.trim(), kind);
      }}
      data-testid="voice-handover"
    >
      {kinds.length > 1 && (
        <SegmentedSelect
          aria-label={t("studio.live.task.who")}
          value={kind}
          onChange={setPicked}
          options={kinds.map((value) => ({
            value,
            // i18n-keys: studio.live.task.kind.
            label: t(`studio.live.task.kind.${value}`),
          }))}
        />
      )}
      <Input
        autoFocus
        className="min-w-0 flex-1 basis-48"
        aria-label={t("studio.live.task.handOver")}
        placeholder={t("studio.live.task.placeholder")}
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <Button type="submit" disabled={!text.trim()}>
        {t("studio.live.task.send")}
      </Button>
    </form>
  );
}
