/** Whether the engine is away on purpose (a measurement pause, a restart or a switch): errors then say so calmly. */
let calm: "paused" | "waiting" | null = null;
export const setCalm = (next: "paused" | "waiting" | null) => {
  calm = next;
};
export const getCalm = () => calm;
