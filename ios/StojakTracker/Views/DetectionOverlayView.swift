import SwiftUI

struct DetectionOverlayView: View {
    let aim: AimResult?
    let frameSize: CGSize
    let targetFound: Bool

    var body: some View {
        GeometryReader { geo in
            let videoRect = TrackingGeometry.aspectFitRect(contentSize: frameSize, in: geo.size)

            ZStack(alignment: .topLeading) {
                // Center crosshair at frame center
                Path { path in
                    let cx = videoRect.midX
                    let cy = videoRect.midY
                    path.move(to: CGPoint(x: cx - 14, y: cy))
                    path.addLine(to: CGPoint(x: cx + 14, y: cy))
                    path.move(to: CGPoint(x: cx, y: cy - 14))
                    path.addLine(to: CGPoint(x: cx, y: cy + 14))
                }
                .stroke(Color.yellow, lineWidth: 2)

                if targetFound, let aim {
                    let box = CGRect(
                        x: videoRect.minX + aim.topLeftBox.minX * videoRect.width,
                        y: videoRect.minY + aim.topLeftBox.minY * videoRect.height,
                        width: aim.topLeftBox.width * videoRect.width,
                        height: aim.topLeftBox.height * videoRect.height
                    )

                    let point = CGPoint(
                        x: videoRect.minX + aim.aimPoint.x * videoRect.width,
                        y: videoRect.minY + aim.aimPoint.y * videoRect.height
                    )

                    Rectangle()
                        .path(in: box)
                        .stroke(Color.green, lineWidth: 2.5)

                    Text(String(format: "person · %@ %.0f%%", aim.sourceLabel, aim.confidence * 100))
                        .font(.caption.bold())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.green.opacity(0.85))
                        .foregroundStyle(.black)
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                        .offset(x: max(4, box.minX), y: max(4, box.minY - 22))

                    Circle()
                        .fill(Color.red)
                        .frame(width: 12, height: 12)
                        .overlay(Circle().stroke(Color.white, lineWidth: 1.5))
                        .position(point)
                }
            }
            .frame(width: geo.size.width, height: geo.size.height, alignment: .topLeading)
        }
        .allowsHitTesting(false)
    }
}
