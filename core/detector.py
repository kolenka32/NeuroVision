import cv2
from ultralytics import YOLO
from pathlib import Path

class NeuroVisionDetector:

    def __init__(self):
        print("[NeuroVision] Loading YOLO11n...")

        self.device = 0

        self.model = YOLO('yolo11n.pt')

        print("[NeuroVision] Model loaded!")

    def process_video(self, video_path):
        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError("Video file not found.", video_path)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError("Cannot open video file.", video_path)

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_path = Path("data/output/result.mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps if fps > 0 else 25,
            (width, height)
        )

        frame_count = 0

        print("[NeuroVision] Processing video...")

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_count += 1

                # Обрабатываем каждый второй кадр
                if frame_count % 2 == 0:

                    results = self.model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        imgsz=512,
                        conf=0.35,
                        device=self.device,
                        half=False,
                        verbose=False
                    )

                    annotated = results[0].plot()

                else:
                    annotated = frame

                writer.write(annotated)

                cv2.imshow(
                    "NeuroVision - Object Intelligence",
                    annotated
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

        print(f"[NeuroVision] Finished: {output_path}")


if __name__ == "__main__":
    detector = NeuroVisionDetector()

    detector.process_video(
        "data/input/video.mp4"
    )