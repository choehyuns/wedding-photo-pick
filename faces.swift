// 미리보기 경로를 한 줄씩 받아 얼굴·눈·미적 점수를 JSON 한 줄로 돌려준다. 전부 이 맥 안에서만 계산한다(Vision, Core Image).
import CoreImage
import Foundation
import ImageIO
import Vision

setvbuf(stdout, nil, _IOLBF, 0)
let ci = CIDetector(ofType: CIDetectorTypeFace, context: nil, options: [CIDetectorAccuracy: CIDetectorAccuracyHigh, CIDetectorMinFeatureSize: 0.02])

// 눈 벌어짐 = 눈 윤곽 넓이 / 폭². 얼굴이 기울어도 값이 변하지 않는다.
func openness(_ r: VNFaceLandmarkRegion2D?, _ size: CGSize) -> [Double] {
    guard let p = r?.pointsInImage(imageSize: size), p.count >= 4 else { return [-1, 0] }
    var area = 0.0, width = 0.0
    for i in 0..<p.count {
        let a = p[i], b = p[(i + 1) % p.count]
        area += Double(a.x * b.y - b.x * a.y)
        for q in p { width = max(width, Double(hypot(a.x - q.x, a.y - q.y))) }
    }
    return width > 0 ? [abs(area) / 2 / (width * width), width] : [-1, 0]
}
func box(_ b: CGRect) -> [Double] { [b.minX, 1 - b.maxY, b.width, b.height].map { Double($0) } }   // 왼쪽 위 기준 0~1

// 한 얼굴 조각(정사각형)에서 가운데 얼굴 하나만 본다
func face(_ im: CGImage) -> Any {
    let size = CGSize(width: im.width, height: im.height), h = VNImageRequestHandler(cgImage: im)
    let lm = VNDetectFaceLandmarksRequest()
    try? h.perform([lm])
    let mid = { (b: CGRect) in hypot(b.midX - 0.5, b.midY - 0.5) }
    guard let f = (lm.results ?? []).min(by: { mid($0.boundingBox) < mid($1.boundingBox) }), mid(f.boundingBox) < 0.25 else { return NSNull() }
    let q = VNDetectFaceCaptureQualityRequest(); q.inputFaceObservations = [f]; try? h.perform([q])
    let b = f.boundingBox
    let px = CGRect(x: b.minX * size.width, y: b.minY * size.height, width: b.width * size.width, height: b.height * size.height)
    var d: [String: Any] = ["yaw": f.yaw?.doubleValue ?? 0, "pitch": f.pitch?.doubleValue ?? 0, "lm": f.landmarks?.confidence ?? 0,
                            "q": q.results?.first?.faceCaptureQuality ?? -1,
                            "L": openness(f.landmarks?.leftEye, size)[0], "R": openness(f.landmarks?.rightEye, size)[0]]
    let cif = (ci?.features(in: CIImage(cgImage: im), options: [CIDetectorEyeBlink: true, CIDetectorSmile: true]) ?? []).compactMap { $0 as? CIFaceFeature }
    if let c = cif.max(by: { iou($0.bounds, px) < iou($1.bounds, px) }), iou(c.bounds, px) > 0.25 { d["ci"] = [c.leftEyeClosed, c.rightEyeClosed, c.hasSmile] }
    return d
}
func open(_ path: String) -> CGImage? {
    guard let s = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(s, 0, nil)
}
// 입력 한 줄: 미리보기경로 <탭> 얼굴조각띠경로(없으면 -)
func analyze(_ line: String) -> [String: Any] {
    let a = line.components(separatedBy: "\t")
    guard a.count == 2, let im = open(a[0]) else { return ["error": "열 수 없음"] }
    let h = VNImageRequestHandler(cgImage: im), ae = VNCalculateImageAestheticsScoresRequest(), hu = VNDetectHumanRectanglesRequest()
    hu.upperBodyOnly = true
    try? h.perform([ae]); try? h.perform([hu])
    var r: [String: Any] = ["humans": (hu.results ?? []).map { box($0.boundingBox) }, "faces": [Any]()]
    if let x = ae.results?.first { r["aes"] = x.overallScore }
    if a[1] != "-", let s = open(a[1]) {
        r["faces"] = (0..<(s.width / s.height)).map { i in s.cropping(to: CGRect(x: i * s.height, y: 0, width: s.height, height: s.height)).map(face) ?? NSNull() }
    }
    return r
}
func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
    let i = a.intersection(b); if i.isNull { return 0 }
    let s = i.width * i.height; return s / (a.width * a.height + b.width * b.height - s)
}
while let line = readLine() {
    autoreleasepool {
        let d = try! JSONSerialization.data(withJSONObject: analyze(line))
        print(String(data: d, encoding: .utf8)!)
    }
}
