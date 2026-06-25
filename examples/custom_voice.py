"""CustomVoice: プリセット話者 + 感情制御によるナレーション生成"""

import argparse
from pathlib import Path

import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

SPEAKERS = [
    "Ono_Anna", "Feng_Qiang", "Emily_Johnson", "Kim_Minjun",
    "Schneider_Hans", "Dubois_Marie", "Ivanov_Alexei",
    "Silva_Carlos", "Rossi_Marco",
]


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS CustomVoice サンプル")
    parser.add_argument("--text", type=str, default="本日は、最新のAI技術についてご紹介します。")
    parser.add_argument("--speaker", type=str, default="Ono_Anna", choices=SPEAKERS)
    parser.add_argument("--instruct", type=str, default="落ち着いた、プロフェッショナルな口調で")
    parser.add_argument("--language", type=str, default="Japanese")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    parser.add_argument("--output", type=str, default="output/custom_voice.wav")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    print(f"モデルをロード中: {args.model}")
    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )

    print(f"話者: {args.speaker} / 指示: {args.instruct}")
    print(f"テキスト: {args.text}")

    wavs, sr = model.generate_custom_voice(
        text=args.text,
        language=args.language,
        speaker=args.speaker,
        instruct=args.instruct,
    )

    sf.write(args.output, wavs[0], sr)
    print(f"音声を保存しました: {args.output}")


if __name__ == "__main__":
    main()
