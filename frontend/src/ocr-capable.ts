/** Loaded models that can answer `/v1/ocr`: OCR engines and VLMs (the route's fallback). */
export const ocrCapable = (m: { kind: string; loaded: boolean }): boolean =>
  m.loaded && /ocr|vlm/i.test(m.kind);
