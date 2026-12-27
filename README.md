# Janken App

## 概要

カメラによるジェスチャー認識を利用した、
コンピューターとの自動じゃんけんアプリです。

## 機能

- カメラによるグー・チョキ・パーの認識
- コンピューターのランダムな手の選択
- 勝敗判定
- あいこの場合の自動再戦
- WAVファイルによる音声再生
- コンピューターの手の画像表示

## 使用技術

- Python
- OpenCV
- MediaPipe
- gTTS
- SoundFile
- SoundDevice
- uv

## 環境構築

```bash
uv sync
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o models/hand_landmarker.task
```

## 実行方法

```bash
uv run python auto_game.py
```

Qキーを押すとゲームを終了できます。

## Image Credits

Twemoji graphics © Twitter, Inc. and other contributors.

Licensed under CC BY 4.0.

https://github.com/twitter/twemoji

https://creativecommons.org/licenses/by/4.0/

Images are resized for display.
