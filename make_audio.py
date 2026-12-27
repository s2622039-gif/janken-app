from gtts import gTTS
from pathlib import Path
from io import BytesIO
import soundfile as sf


# 音声ファイルの保存先
audio_dir = Path(__file__).parent / "media/audio"

audio_dir.mkdir(parents=True, exist_ok=True)


# 生成する音声
voices = {
    "start.wav": "じゃんけん、ぽん！",
    "draw.wav": "あいこでしょ！",
    "win.wav": "あなたの勝ち！",
    "lose.wav": "あなたの負け！"
}


# 音声ファイルの生成
for filename, text in voices.items():

    tts = gTTS(text=text, lang="ja")

    mp3_data = BytesIO()

    tts.write_to_fp(mp3_data)
    mp3_data.seek(0)

    data, samplerate = sf.read(mp3_data)

    sf.write(
        str(audio_dir / filename),
        data,
        samplerate,
        subtype="PCM_16"
    )

    print(f"作成完了: {filename}")


print("すべての音声ファイルを作成しました")