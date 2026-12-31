/** How far apart two small RGBA pictures are: the mean, over the pixels, of the channel that moved most. One channel
 * or a brightness alone misses a change of colour (red and blue on white share their green). */
export function pictureDistance(
  before: Uint8ClampedArray,
  now: Uint8ClampedArray,
): number {
  let sum = 0;
  for (let i = 0; i < now.length; i += 4)
    sum += Math.max(
      Math.abs(now[i] - before[i]),
      Math.abs(now[i + 1] - before[i + 1]),
      Math.abs(now[i + 2] - before[i + 2]),
    );
  return sum / (now.length / 4);
}
