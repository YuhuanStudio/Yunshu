import { Button } from "@yuhuanowo/yunui";
import { t, useLocale } from "./i18n/index.ts";

export function AdminKeyButton({ baseUrl }: { baseUrl: string }) {
  useLocale();
  return (
    <Button
      size="sm"
      variant="secondary"
      className="mt-2 flex w-fit"
      data-testid="enter-admin-key"
      onClick={() =>
        void import("./request-admin-key.ts").then((m) =>
          m.requestAdminKey(baseUrl),
        )
      }
    >
      {t("errors.adminKey.enter")}
    </Button>
  );
}
