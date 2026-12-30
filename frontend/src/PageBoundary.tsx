import { Component, type ErrorInfo, type ReactNode } from "react";
import { Button, StateMessage } from "@yuhuanowo/yunui";
import { BoundedText } from "@yuhuanowo/yunui/patterns";
import { t } from "./i18n/index.ts";
import { reloadForChunk } from "./lazy-page";

// A failed page-chunk import stays failed in the browser: only a reload loads it again.
const CHUNK_FAILED = /dynamically imported module|Importing a module script failed|module script/i;

/**
 * One page's error must not blank the app: the shell, the navigation and every other page keep
 * working. The fallback names the error, offers a retry (which remounts the page) and the docs.
 */
export class PageBoundary extends Component<
  { children: ReactNode; page: string; onDocs?: () => void },
  { error: Error | null; attempt: number }
> {
  state = { error: null as Error | null, attempt: 0 };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(
      "console page failed",
      this.props.page,
      error,
      info.componentStack,
    );
  }

  componentDidUpdate(prev: { page: string }) {
    // Moving to another page clears the failure; the failing page stays failed until retried.
    if (prev.page !== this.props.page && this.state.error)
      this.setState({ error: null });
  }

  render() {
    if (this.state.error)
      return (
        <StateMessage
          role="alert"
          data-testid="page-error"
          status="error"
          size="section"
          as="h1"
          title={t("shell.boundary.title")}
          description={
            <>
              {t("shell.boundary.body")}
              <BoundedText
                className="mt-2 font-mono text-xs"
                maxLines={4}
                text={this.state.error.message}
              />
            </>
          }
          retryLabel={t("shell.boundary.retry")}
          onRetry={() =>
            CHUNK_FAILED.test(this.state.error?.message ?? "")
              ? reloadForChunk()
              : this.setState((s) => ({ error: null, attempt: s.attempt + 1 }))
          }
          action={
            this.props.onDocs && (
              <Button size="sm" variant="ghost" onClick={this.props.onDocs}>
                {t("shell.boundary.docs")}
              </Button>
            )
          }
        />
      );
    return (
      <div key={this.state.attempt} className="contents">
        {this.props.children}
      </div>
    );
  }
}
