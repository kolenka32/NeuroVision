import cv2
import mediapipe as mp
import numpy as np
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT = str(BASE_DIR / "data" / "input" / "video.mp4")
OUTPUT = str(BASE_DIR / "data" / "output" / "pig_video.mp4")

STICKER_PATH = BASE_DIR / "assets" / "pig.png"

PIG_STICKER = cv2.imread(
    str(STICKER_PATH),
    cv2.IMREAD_UNCHANGED
)

if PIG_STICKER is None:
    raise FileNotFoundError(
        f"Не удалось загрузить стикер: {STICKER_PATH}"
    )

print("Стикер загружен:", PIG_STICKER.shape)

# Если PNG без прозрачности, добавляем непрозрачный альфа-канал
if PIG_STICKER.ndim == 3 and PIG_STICKER.shape[2] == 3:
    alpha = np.full(
        PIG_STICKER.shape[:2] + (1,),
        255,
        dtype=np.uint8
    )
    PIG_STICKER = np.concatenate(
        [PIG_STICKER, alpha],
        axis=2
    )

def draw_pig_mask(frame, landmarks):
    h, w = frame.shape[:2]

    left_eye = landmarks[33]
    right_eye = landmarks[263]
    nose = landmarks[1]

    lx, ly = int(left_eye.x * w), int(left_eye.y * h)
    rx, ry = int(right_eye.x * w), int(right_eye.y * h)
    nx, ny = int(nose.x * w), int(nose.y * h)

    eye_distance = math.hypot(rx - lx, ry - ly)

    if eye_distance < 5:
        return frame

    # Размер стикера
    scale = 3.0

    sticker_width = int(eye_distance * scale)
    sticker_height = int(
        sticker_width *
        PIG_STICKER.shape[0] / PIG_STICKER.shape[1]
    )

    sticker = cv2.resize(
        PIG_STICKER,
        (sticker_width, sticker_height),
        interpolation=cv2.INTER_AREA
    )

    # Поворот стикера вслед за наклоном головы
    angle = math.degrees(
        math.atan2(ry - ly, rx - lx)
    )

    center = (sticker_width // 2, sticker_height // 2)

    matrix = cv2.getRotationMatrix2D(
        center, -angle, 1.0
    )

    sticker = cv2.warpAffine(
        sticker,
        matrix,
        (sticker_width, sticker_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    # Позиция стикера
    x = nx - sticker_width // 2
    y = ny - sticker_height // 2

    # Обрезка по границам видео
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w, x + sticker_width)
    y2 = min(h, y + sticker_height)

    if x1 >= x2 or y1 >= y2:
        return frame

    sx1 = x1 - x
    sy1 = y1 - y

    sticker_crop = sticker[
        sy1:sy1 + (y2-y1),
        sx1:sx1 + (x2-x1)
    ]

    # Наложение с прозрачностью
    roi = frame[y1:y2, x1:x2]

    alpha = sticker_crop[:, :, 3:4].astype(
        np.float32
    ) / 255.0

    foreground = sticker_crop[:, :, :3].astype(
        np.float32
    )

    background = roi.astype(np.float32)

    result = foreground * alpha + background * (1 - alpha)

    frame[y1:y2, x1:x2] = np.clip(
        result, 0, 255
    ).astype(np.uint8)

    return frame




def main():
    Path("data/output").mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(INPUT)

    if not cap.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {INPUT}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        OUTPUT,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Не удалось создать выходное видео")

    mp_face_mesh = mp.solutions.face_mesh

    frame_number = 0

    try:
        with mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=4,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as face_mesh:

            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb)

                if results.multi_face_landmarks:
                    for face in results.multi_face_landmarks:
                        frame = draw_pig_mask(frame, face.landmark)

                # Сохраняем обработанный кадр
                writer.write(frame)

                # Показываем видео
                cv2.imshow("NeuroVision - Pig Filter", frame)

                frame_number += 1

                # Q — выход, ESC — выход
                key = cv2.waitKey(max(1, int(1000 / fps))) & 0xFF

                if key == ord("q") or key == 27:
                    break

                if frame_number % 30 == 0:
                    print(f"Обработано кадров: {frame_number}")

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"\nВидео сохранено: {OUTPUT}")


if __name__ == "__main__":
    main()
