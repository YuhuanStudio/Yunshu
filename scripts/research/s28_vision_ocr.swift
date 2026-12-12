// SPEC-28 ANE / CPU OCR arm: Apple Vision text recognition in a resident process.
// stdin: one image path per line.  stdout: one JSON line per image {"ms": <recognize ms>, "text": "..."}.
// usage: s28_vision_ocr [--cpu]   (--cpu pins the request to the CPU; default lets Vision pick, ANE-backed)
import Foundation
import Vision
import CoreGraphics
import ImageIO

let cpuOnly = CommandLine.arguments.contains("--cpu")

func recognize(_ path: String) -> (Double, String)? {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = true
    req.recognitionLanguages = ["en-US"]
    if cpuOnly { req.usesCPUOnly = true }
    let handler = VNImageRequestHandler(cgImage: img, options: [:])
    let t0 = DispatchTime.now().uptimeNanoseconds
    do { try handler.perform([req]) } catch { return nil }
    let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    return (ms, lines.joined(separator: " "))
}

while let line = readLine() {
    let path = line.trimmingCharacters(in: .whitespacesAndNewlines)
    if path.isEmpty { continue }
    if let (ms, text) = recognize(path) {
        let obj: [String: Any] = ["ms": ms, "text": text]
        let data = try! JSONSerialization.data(withJSONObject: obj)
        print(String(data: data, encoding: .utf8)!)
    } else {
        print("{\"error\": \"recognize failed\"}")
    }
    fflush(stdout)
}
