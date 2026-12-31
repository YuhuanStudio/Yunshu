/** One quiet row over the engine's pages: what the page can do, at the right. The pages themselves are in the sidebar. */
export default function EngineNav({
  onSlot,
}: {
  onSlot: (el: HTMLElement | null) => void;
}) {
  return (
    <div
      ref={onSlot}
      data-testid="page-actions"
      className="mb-4 flex flex-wrap items-center justify-end gap-2 empty:hidden"
    />
  );
}
