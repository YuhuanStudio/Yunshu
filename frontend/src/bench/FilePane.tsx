import { Suspense, useState } from "react";
import {
  Badge,
  Button,
  IconButton,
  SegmentedTray,
  StateMessage,
  toast,
} from "@yuhuanowo/yunui";
import { Copy, Download, FileQuestion, FileText, ImageOff } from "lucide-react";
import { ByteValue } from "../ByteValue.tsx";
import { CodeBlock } from "../LazyCodeBlock.tsx";
import { t } from "../i18n/index.ts";
import { lazyPart } from "../lazy-page.ts";
import { saveBlob } from "../save-blob.ts";
import { copyText } from "../secure-context.ts";
import type { PickedFile } from "./store.ts";

const Markdown = lazyPart(() => import("../chat/AnswerMarkdown"));

/** The empty "files" tab. */
export function FilesEmpty({ onPick }: { onPick: () => void }) {
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center p-4">
      <StateMessage
        size="panel"
        icon={<FileText />}
        title={t("work.bench.filesEmpty")}
        description={t("bench.filesHelp")}
        action={
          <Button size="sm" variant="secondary" onClick={onPick}>
            {t("work.bench.filesOpen")}
          </Button>
        }
      />
    </div>
  );
}

/** One picked file, read only. */
export function FilePane({ picked }: { picked: PickedFile }) {
  const { file, show, text = "", url, cut } = picked;
  const markdown = /\.(md|markdown|mdx)$/i.test(file.name);
  const [view, setView] = useState("preview");
  const [broken, setBroken] = useState(false);
  const extension = /\.([a-z0-9]+)$/i.exec(file.name)?.[1]?.toLowerCase();
  return (
    <div className="flex min-h-0 flex-1 flex-col" data-testid="bench-file">
      <div className="flex min-w-0 items-center gap-2 px-3 py-2 text-xs">
        <span className="min-w-0 truncate" title={file.name}>
          {file.name}
        </span>
        <Badge variant="secondary">{t("bench.readOnly")}</Badge>
        <span className="mr-auto shrink-0 text-muted-foreground">
          <ByteValue bytes={file.size} />
        </span>
        {show === "text" && markdown && (
          <SegmentedTray
            aria-label={t("bench.view")}
            value={view}
            options={[
              { value: "preview", label: t("bench.preview") },
              { value: "source", label: t("bench.source") },
            ]}
            onChange={setView}
          />
        )}
        {show === "text" && (
          <IconButton
            size="sm"
            label={t("bench.copy")}
            icon={<Copy size={14} />}
            onClick={() =>
              void copyText(text).then(
                () => toast.success(t("bench.copied")),
                () => toast.error(t("bench.copyFailed")),
              )
            }
          />
        )}
        <IconButton
          size="sm"
          label={t("bench.download")}
          icon={<Download size={14} />}
          onClick={() => saveBlob(file.name, file)}
        />
      </div>
      {cut && (
        <p className="px-3 pb-2 text-xs text-muted-foreground">
          {t("bench.cut")}
        </p>
      )}
      {show === "pdf" ? (
        <iframe title={file.name} src={url} className="min-h-0 flex-1" />
      ) : (
        <div className="min-h-0 flex-1 overflow-auto px-3 pb-3">
          {show === "image" ? (
            broken ? (
              <StateMessage
                size="panel"
                icon={<ImageOff />}
                title={t("bench.cannotShow")}
              />
            ) : (
              <img
                src={url}
                alt={file.name}
                className="mx-auto max-w-full"
                onError={() => setBroken(true)}
              />
            )
          ) : show === "none" ? (
            <StateMessage
              size="panel"
              icon={<FileQuestion />}
              title={t("bench.cannotShow")}
              description={t("bench.cannotShowHelp")}
            />
          ) : markdown && view === "preview" ? (
            <Suspense fallback={<p className="whitespace-pre-wrap">{text}</p>}>
              <Markdown content={text} />
            </Suspense>
          ) : text.length > 100_000 ? (
            // too long to colour without freezing the page
            <pre className="font-mono text-xs whitespace-pre-wrap">{text}</pre>
          ) : (
            <CodeBlock
              language={extension ?? "text"}
              filename={file.name}
              showLineNumbers
              defaultExpanded
            >
              {text}
            </CodeBlock>
          )}
        </div>
      )}
    </div>
  );
}
