import cv2
import math
import mediapipe as mp
import time
from pathlib import Path


# 角度を計算する関数
def calculate_angle(a, b, c):

    ba = (
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    )

    bc = (
        c.x - b.x,
        c.y - b.y,
        c.z - b.z
    )

    dot = sum(x * y for x, y in zip(ba, bc))

    norm_ba = math.sqrt(sum(x ** 2 for x in ba))
    norm_bc = math.sqrt(sum(x ** 2 for x in bc))

    if norm_ba == 0 or norm_bc == 0:
        return None

    cos_theta = dot / (norm_ba * norm_bc)
    cos_theta = max(-1, min(1, cos_theta))

    return math.degrees(math.acos(cos_theta))


def detect_gesture(hand):

    finger_points = [
        (5, 6, 8),
        (9, 10, 12),
        (13, 14, 16),
        (17, 18, 20)
    ]

    fingers = []
    angles = []

    for a, b, c in finger_points:

        angle = calculate_angle(
            hand[a],
            hand[b],
            hand[c]
        )

        if angle is None:
            return "UNKNOWN"

        angles.append(round(angle, 1))

        if angle >= 140:
            fingers.append(1)

        elif angle <= 120:
            fingers.append(0)

        else:
            fingers.append(-1)

    # 各指の角度と判定結果を確認
    print(
        f"\r角度: {angles} 判定: {fingers}     ",
        end="",
        flush=True
    )

    if fingers == [0, 0, 0, 0]:
        return "ROCK"

    elif fingers == [1, 1, 0, 0]:
        return "SCISSORS"

    elif fingers == [1, 1, 1, 1]:
        return "PAPER"

    else:
        return "UNKNOWN"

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
            mp_image,
            timestamp
        )

        height, width = frame.shape[:2]

        # 手が認識されなかった場合の初期値
        gesture = "NO HAND"

        for hand, world_hand in zip(
            result.hand_landmarks,
            result.hand_world_landmarks
        ):

            # ジェスチャーの判定
            gesture = detect_gesture(world_hand)

            points = []

            # 特徴点の描画
            for i, landmark in enumerate(hand):

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    str(i),
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )

            # 骨格の描画
            for start, end in connections:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 0, 0),
                    2
                )

        # 判定結果の色を指定
        if gesture in ["ROCK", "SCISSORS", "PAPER"]:
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)

        # 判定結果の表示
        cv2.putText(
            frame,
            gesture,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            color,
            3
        )

        # カメラ映像の表示
        cv2.imshow("Gesture Recognition", frame)

        # qキーで終了
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()