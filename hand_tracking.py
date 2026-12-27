import cv2
import mediapipe as mp
import time
from pathlib import Path


# モデルファイルの指定
model_path = Path(__file__).parent / "models/hand_landmarker.task"

# MediaPipeの設定
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1
)

detector = mp.tasks.vision.HandLandmarker.create_from_options(
    options
)

# 手の骨格をつなぐ線
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# カメラの起動
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    detector.close()
    raise RuntimeError("カメラを起動できません")

last_timestamp = -1

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # 左右反転
        frame = cv2.flip(frame, 1)

        # BGRからRGBに変換
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # MediaPipe用の画像に変換
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # 時間をミリ秒で取得
        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            last_timestamp + 1
        )

        last_timestamp = timestamp

        # 手の特徴点を取得
        result = detector.detect_for_video(
            mp_image, timestamp
        )

        height, width = frame.shape[:2]

        for hand in result.hand_landmarks:

            points = []

            # 21個の特徴点を取得
            for i, landmark in enumerate(hand):

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

                # 特徴点を描画
                cv2.circle(
                    frame, (x, y), 5,
                    (0, 255, 0), -1
                )

                # 特徴点の番号を表示
                cv2.putText(
                    frame, str(i),
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1
                )

            # 特徴点同士を線でつなぐ
            for start, end in connections:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 0, 0),
                    2
                )

        cv2.imshow("Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()