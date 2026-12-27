import cv2
from pathlib import Path


BASE_DIR = Path(__file__).parent
IMAGE_DIR = BASE_DIR / "media/images"


# 画像の読み込み
def load_hand_images():

    files = {
        "ROCK": "rock.png",
        "SCISSORS": "scissors.png",
        "PAPER": "paper.png"
    }

    images = {}

    for hand, filename in files.items():

        image = cv2.imread(
            str(IMAGE_DIR / filename),
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            raise FileNotFoundError(filename)

        images[hand] = image

    return images


# 画像を画面に表示する関数
def draw_hand(screen, images, hand, x, y, size):

    if hand not in images:
        return

    image = images[hand]

    # 画像サイズを調整
    image = cv2.resize(image, (size, size))

    # 表示する領域
    region = screen[y:y + size, x:x + size]

    if region.shape[:2] != (size, size):
        return

    # PNG画像の透明部分を処理
    if image.shape[2] == 4:

        alpha = image[:, :, 3:4] / 255.0

        region[:] = (
            image[:, :, :3] * alpha
            + region * (1 - alpha)
        ).astype(region.dtype)

    else:

        region[:] = image