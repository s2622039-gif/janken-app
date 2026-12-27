import cv2
import mediapipe as mp
import random
import time
import sounddevice as sd
import soundfile as sf
from hand_images import load_hand_images, draw_hand
from pathlib import Path
from game import detect_gesture, judge


BASE_DIR = Path(__file__).parent
AUDIO_DIR = BASE_DIR / "media/audio"

HANDS = ["ROCK", "SCISSORS", "PAPER"]

# 手を確定するまでの時間
HOLD_TIME = 0.4


# 音声再生
def play_audio(filename):

    path = AUDIO_DIR / filename

    data, samplerate = sf.read(
        str(path),
        dtype="float32"
    )

    sd.play(data, samplerate, blocking=False)


# 音声が再生中か確認
def is_playing():

    return sd.get_stream().active


def main():
    images = load_hand_images()

    # MediaPipeの設定
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(
                BASE_DIR / "models/hand_landmarker.task"
            )
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1
    )

    detector = (
        mp.tasks.vision.HandLandmarker.create_from_options(
            options
        )
    )

    # カメラの起動
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        cap.release()
        detector.close()
        print("カメラを起動できません")
        return

    # ゲームの初期設定
    state = "READY"
    state_time = time.monotonic()

    round_number = 1
    last_timestamp = -1

    candidate = None
    candidate_time = 0

    user = "-"
    computer = "-"
    outcome = "-"

    finished = False

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp = max(
                time.monotonic_ns() // 1_000_000,
                last_timestamp + 1
            )

            last_timestamp = timestamp

            result = detector.detect_for_video(
                mp_image,
                timestamp
            )

            gesture = "NO HAND"

            if result.hand_world_landmarks:

                gesture = detect_gesture(
                    result.hand_world_landmarks[0]
                )

            now = time.monotonic()

            # ================================
            # 開始待機
            # ================================

            if state == "READY":

                message = "Get ready!"

                if now - state_time >= 2:

                    play_audio("start.wav")
                    state = "CALL"

            # ================================
            # 掛け声
            # ================================

            elif state == "CALL":

                message = "Janken..."

                if not is_playing():

                    state = "DETECT"
                    candidate = None

            # ================================
            # 手の自動認識
            # ================================

            elif state == "DETECT":

                message = "Show your hand!"

                if gesture in HANDS:

                    if candidate != gesture:

                        candidate = gesture
                        candidate_time = now

                    elif now - candidate_time >= HOLD_TIME:

                        user = gesture

                        computer = random.choice(HANDS)

                        outcome = judge(user, computer)

                        state = "RESULT"
                        state_time = now

                        print(
                            user,
                            computer,
                            outcome
                        )

                        if outcome == "WIN":

                            play_audio("win.wav")

                        elif outcome == "LOSE":

                            play_audio("lose.wav")

                else:

                    candidate = None

            # ================================
            # 勝敗表示
            # ================================

            elif state == "RESULT":

                message = outcome

                # あいこの場合
                if outcome == "DRAW":

                    if now - state_time >= 2:

                        round_number += 1

                        user = "-"
                        computer = "-"
                        outcome = "-"

                        play_audio("draw.wav")

                        state = "CALL"

                # 勝ち負けが決まった場合
                else:

                    if (
                        now - state_time >= 3
                        and not is_playing()
                    ):

                        finished = True

            # ================================
            # 画面の作成
            # ================================

            height, width = frame.shape[:2]

            # カメラ映像の横にPC用の領域を追加
            screen = cv2.copyMakeBorder(
                frame,
                0,
                0,
                0,
                320,
                cv2.BORDER_CONSTANT,
                value=(35, 35, 35)
            )

            # 認識結果
            cv2.putText(
                screen,
                f"YOU: {gesture}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # ラウンド表示
            cv2.putText(
                screen,
                f"ROUND {round_number}",
                (width + 20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # 自分の確定した手
            cv2.putText(
                screen,
                f"YOU: {user}",
                (width + 20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # PCの手
            cv2.putText(
                screen,
                "COMPUTER",
                (width + 20, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

                        # PCの手を画像で表示
            image_size = min(160, height - 260)

            if image_size > 0:

                draw_hand(
                    screen,
                    images,
                    computer,
                    width + (320 - image_size) // 2,
                    200,
                    image_size
                )

            # PCの手を文字でも表示
            cv2.putText(
                screen,
                computer,
                (width + 40, min(390, height - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 255),
                3
            )

            # 勝敗の色
            if outcome == "WIN":
                color = (0, 255, 0)

            elif outcome == "LOSE":
                color = (0, 0, 255)

            else:
                color = (0, 255, 255)

            # ゲームの状態
            cv2.putText(
                screen,
                message,
                (20, height - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                3
            )

            cv2.imshow("Auto Janken", screen)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or finished:
                break

    finally:

        sd.stop()
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()