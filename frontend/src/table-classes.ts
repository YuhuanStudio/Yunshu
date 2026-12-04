/**
 * The one table composition of the console (the Yunxin model-page tables, same YunUI): auto layout where the entity
 * column takes the slack (`w-full`), tighter 12 px cell padding, numbers right-aligned in mono tabular figures, and a
 * secondary value never adds height. Spread `TABLE_CLASS` on every `<Table>`.
 */
export const TABLE_CLASS = "[&_th]:px-3 [&_td]:px-3";
/** The entity column: takes the slack but never pushes the table wider, so the name truncates on a phone. */
export const ENTITY_CELL = "w-full max-w-0";
/** A numeric cell: right-aligned mono figures that never wrap. */
export const NUM_CELL = "text-right font-mono tabular-nums whitespace-nowrap";
