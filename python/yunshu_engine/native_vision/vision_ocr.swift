// Apple Vision text recognition in a resident process (OS OCR service; no model conversion).
// stdin: one JSON object per line {"path": "...", "lang": "en-US"|null}; a bare path line is accepted too.
// stdout: one JSON line per image {"ms": <recognize ms>, "text": "...", "lines": n} or {"error": "..."}.
// usage: vision_ocr [--cpu]       --cpu pins the request to the CPU (VNRequest.usesCPUOnly)
//        vision_ocr --devices     prints the compute devices Vision lists for text recognition, then exits
import Foundation
import Vision
import CoreGraphics
import ImageIO

let cpuOnly = CommandLine.arguments.contains("--cpu")

func makeRequest(_ lang: String?) -> VNRecognizeTextRequest {
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = true
    req.recognitionLanguages = [lang ?? "en-US"]
    if cpuOnly { req.usesCPUOnly = true }
    return req
}

if CommandLine.arguments.contains("--devices") {
    let req = VNRecognizeTextRequest()
    var out: [String: Any] = ["revision": req.revision]
    if #available(macOS 14.0, *) {
        var stages: [String: [String]] = [:]
        let supported = (try? req.supportedComputeStageDevices) ?? [:]
        for (stage, devs) in supported {
            stages[stage.rawValue] = devs.map { String(describing: $0) }
        }
        out["supportedComputeStageDevices"] = stages
    }
    let data = try! JSONSerialization.data(withJSONObject: out)
    print(String(data: data, encoding: .utf8)!)
    exit(0)
}

func recognize(_ path: String, _ lang: String?) -> (Double, String, Int)? {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    let req = makeRequest(lang)
    let handler = VNImageRequestHandler(cgImage: img, options: [:])
    let t0 = DispatchTime.now().uptimeNanoseconds
    do { try handler.perform([req]) } catch { return nil }
    let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    return (ms, lines.joined(separator: "\n"), lines.count)
}

while let line = readLine() {
    let raw = line.trimmingCharacters(in: .whitespacesAndNewlines)
    if raw.isEmpty { continue }
    var path = raw
    var lang: String? = nil
    if raw.hasPrefix("{"), let d = raw.data(using: .utf8),
       let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
        path = (o["path"] as? String) ?? ""
        lang = o["lang"] as? String
    }
    if let (ms, text, n) = recognize(path, lang) {
        let obj: [String: Any] = ["ms": ms, "text": text, "lines": n]
        let data = try! JSONSerialization.data(withJSONObject: obj)
        print(String(data: data, encoding: .utf8)!)
    } else {
        print("{\"error\": \"recognize failed\"}")
    }
    fflush(stdout)
}
