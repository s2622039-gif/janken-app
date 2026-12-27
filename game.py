import random
import cv2
import math
import mediapipe as mp
import time
from pathlib import Path


# ========================================
# 角度を計算する関数
# ========================================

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

    # 内積
    dot = sum(x * y for x, y in zip(ba, bc))

    # ベクトルの大きさ
    norm_ba = math.sqrt(sum(x ** 2 for x in ba))
    norm_bc = math.sqrt(sum(x ** 2 for x in bc))

    if norm_ba == 0 or norm_bc == 0:
        return None

    cos_theta = dot / (norm_ba * norm_bc)

    # 計算誤差への対策
    cos_theta = max(-1, min(1, cos_theta))

    return math.degrees(math.acos(cos_theta))


# ========================================
# グー・チョキ・パーの判定
# ========================================

def detect_gesture(hand):

    finger_points = [
        (5, 6, 8),       # 人差し指
        (9, 10, 12),     # 中指
        (13, 14, 16),    # 薬指
        (17, 18, 20)     # 小指
    ]

    fingers = []

    for a, b, c in finger_points:

        angle = calculate_angle(
            hand[a],
            hand[b],
            hand[c]
        )

        if angle is None:
            return "UNKNOWN"

        if angle >= 140:
            fingers.append(1)

        elif angle <= 120:
            fingers.append(0)

        else:
            fingers.append(-1)

    if fingers == [0, 0, 0, 0]:
        return "ROCK"

    elif fingers == [1, 1, 0, 0]:
        return "SCISSORS"

    elif fingers == [1, 1, 1, 1]:
        return "PAPER"

    else:
        return "UNKNOWN"


# ========================================
# 勝敗判定
# ========================================

def judge(user, computer):

    if user == computer:
        return "DRAW"

    elif (
        (user == "ROCK" and computer == "SCISSORS")
        or
        (user == "SCISSORS" and computer == "PAPER")
        or
        (user == "PAPER" and computer == "ROCK")
    ):
        return "WIN"

    else:
        return "LOSE"


# ========================================
# メイン処理
# ========================================

def main():

    # モデルファイルの指定
    model_path = (
        Path(__file__).parent
        / "models/hand_landmarker.task"
    )

    # モデルファイルの確認
    if not model_path.exists():
        print("モデルファイルが見つかりません")
        return

    # MediaPipeの設定
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model_path)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1
    )

    detector = (
        mp.tasks.vision.HandLandmarker.create_from_options(
            options
        )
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
        print("カメラを起動できません")
        cap.release()
        detector.close()
        return

    last_timestamp = -1
    round_number = 1

    # 日本語表示用
    hand_names = {
        "ROCK": "グー",
        "SCISSORS": "チョキ",
        "PAPER": "パー"
    }

    result_names = {
        "WIN": "あなたの勝ち！",
        "LOSE": "あなたの負け！",
        "DRAW": "あいこ！"
    }

    print("========================")
    print("じゃんけんゲーム開始")
    print("SPACE：じゃんけん")
    print("Q：終了")
    print("========================")

    try:

        while True:

            # カメラ画像の取得
            ret, frame = cap.read()

            if not ret:
                print("画像を取得できません")
                break

            # 左右反転
            frame = cv2.flip(frame, 1)

            # BGRからRGBに変換
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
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

            # 初期状態
            gesture = "NO HAND"

            # ========================================
            # 手の認識・骨格描画
            # ========================================

            for hand, world_hand in zip(
                result.hand_landmarks,
                result.hand_world_landmarks
            ):

                # ジェスチャー判定
                gesture = detect_gesture(world_hand)

                points = []

                # 特徴点の取得と描画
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

                # 骨格を線でつなぐ
                for start, end in connections:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 0, 0),
                        2
                    )

            # ========================================
            # 画面表示
            # ========================================

            if gesture in hand_names:
                color = (0, 255, 0)

            else:
                color = (0, 0, 255)

            # ユーザーの手
            cv2.putText(
                frame,
                f"YOU: {gesture}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                color,
                3
            )

            # ラウンド数
            cv2.putText(
                frame,
                f"ROUND: {round_number}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # 操作方法
            cv2.putText(
                frame,
                "SPACE: Play / Q: Quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("Janken Game", frame)

            key = cv2.waitKey(1) & 0xFF

            # Qキーで終了
            if key == ord("q"):
                print("ゲームを終了します")
                break

            # ========================================
            # じゃんけん開始
            # ========================================

            if key == ord(" "):

                # 正しく認識できていない場合
                if gesture not in hand_names:

                    print("手を正しく認識できません")
                    continue

                # ユーザーの手
                user = gesture

                # PCの手をランダムに決定
                computer = random.choice([
                    "ROCK",
                    "SCISSORS",
                    "PAPER"
                ])

                # 勝敗判定
                game_result = judge(
                    user,
                    computer
                )

                # ターミナルに結果を表示
                print("\n========================")
                print(f"第{round_number}ラウンド")
                print("あなた:", hand_names[user])
                print("PC:", hand_names[computer])
                print(result_names[game_result])
                print("========================")

                # ========================================
                # 結果画面
                # ========================================

                cv2.putText(
                    frame,
                    f"PC: {computer}",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (255, 255, 255),
                    3
                )

                # 勝敗による色の変更
                if game_result == "WIN":
                    result_color = (0, 255, 0)

                elif game_result == "LOSE":
                    result_color = (0, 0, 255)

                else:
                    result_color = (0, 255, 255)

                # 勝敗結果を表示
                cv2.putText(
                    frame,
                    game_result,
                    (20, 210),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2.0,
                    result_color,
                    4
                )

                cv2.imshow("Janken Game", frame)

                # 結果を2秒間表示
                result_key = cv2.waitKey(2000) & 0xFF

                if result_key == ord("q"):
                    break

                # あいこの場合
                if game_result == "DRAW":

                    round_number += 1
                    print("あいこでしょ！")

                    continue

                # 勝敗が決まったら終了
                print("ゲーム終了")
                break

    finally:

        # カメラ・MediaPipeの終了処理
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


# ========================================
# プログラム実行
# ========================================

if __name__ == "__main__":
    main()