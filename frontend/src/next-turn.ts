/**
 * What comes from the network draws the page in a turn of its own.
 *
 * Safari runs a promise of the network in the middle of a key press, between two listeners of the `input` event: the
 * page then drew the field without the letter just typed (typed-guard.ts). A message channel and not a timer: a page in
 * the background is not slowed down.
 */
export const nextTurn = (): Promise<void> =>
  new Promise((done) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => {
      port1.close();
      done();
    };
    port2.postMessage(0);
  });

/** The next piece of a stream, handed over in a turn of its own. */
export async function readTurn<T>(reader: {
  read(): Promise<ReadableStreamReadResult<T>>;
}): Promise<ReadableStreamReadResult<T>> {
  const step = await reader.read();
  if (!step.done) await nextTurn();
  return step;
}
