/** What the panels beside a conversation can show. Nothing sends these yet; they are filled by props. */

export interface BenchLine {
  type: "add" | "del" | "ctx";
  text: string;
  old?: number;
  new?: number;
}
export interface BenchChange {
  path: string;
  lines: BenchLine[];
}
export interface BenchJob {
  id: string;
  command: string;
  running: boolean;
  output: string;
  exitCode?: number | null;
  url?: string;
  onStop?: () => void;
}
