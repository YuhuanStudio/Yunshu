import { Suspense } from "react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  Tabs,
  TabsContent,
  TabsList,
  TabsTrigger,
} from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import { lazyPart } from "./lazy-page";
import {
  buildSnippets,
  DIALECT_LABEL,
  type CodeLanguage,
} from "./playground-code";
import type { Dialect } from "./stream";

const CodeBlock = lazyPart(() =>
  import("@yuhuanowo/yunui/code").then((m) => ({ default: m.CodeBlock })),
);
const codeTabs: { value: CodeLanguage; label: string; language: string }[] = [
  { value: "curl", label: "curl", language: "bash" },
  { value: "python", label: "Python", language: "python" },
  { value: "javascript", label: "JavaScript", language: "javascript" },
];

/** The current request as code; its own file, loaded when it is first opened. */
export function PlaygroundCodeDialog({
  open,
  onOpenChange,
  tab,
  onTabChange,
  dialect,
  compare,
  jsonMode,
  request,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  tab: CodeLanguage;
  onTabChange: (tab: CodeLanguage) => void;
  dialect: Dialect;
  compare: boolean;
  jsonMode: string;
  /** The request to write out; null while the dialog is closed. */
  request: Parameters<typeof buildSnippets>[0] | null;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        closeLabel={t("playground.code.close")}
        className="max-w-3xl"
      >
        <DialogHeader>
          <DialogTitle>{t("playground.code.title")}</DialogTitle>
          <DialogDescription>
            {t("playground.code.desc", { dialect: DIALECT_LABEL[dialect] })}
            {compare && t("playground.code.compareNote")}
          </DialogDescription>
        </DialogHeader>
        {request &&
          (() => {
            const code = buildSnippets(request);
            return (
              <Tabs
                value={tab}
                onValueChange={(v) => onTabChange(v as CodeLanguage)}
              >
                <TabsList>
                  {codeTabs.map((t) => (
                    <TabsTrigger key={t.value} value={t.value}>
                      {t.label}
                    </TabsTrigger>
                  ))}
                </TabsList>
                {codeTabs.map((t) => (
                  <TabsContent key={t.value} value={t.value}>
                    <div data-testid={`code-${t.value}`}>
                      <Suspense
                        fallback={
                          <pre className="overflow-auto text-xs">
                            {code.snippets[t.value]}
                          </pre>
                        }
                      >
                        <CodeBlock language={t.language} defaultExpanded>
                          {code.snippets[t.value]}
                        </CodeBlock>
                      </Suspense>
                    </div>
                  </TabsContent>
                ))}
                <p className="mt-3 text-xs text-muted-foreground">
                  {t("playground.code.keyNote")}
                  {code.shortened && t("playground.code.shortened")}
                  {dialect === "messages" &&
                    jsonMode === "json" &&
                    t("playground.code.noJson")}
                </p>
              </Tabs>
            );
          })()}
      </DialogContent>
    </Dialog>
  );
}
