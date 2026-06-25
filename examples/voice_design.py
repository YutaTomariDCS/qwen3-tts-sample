"""VoiceDesign: 自然言語で声質を設計して音声を生成"""

import argparse
from pathlib import Path

import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS VoiceDesign サンプル")
    parser.add_argument("--text", type=str, default="やったー！レベルアップだ！")
    parser.add_argument(
        "--instruct", type=str,
        default="14歳の元気な少女、明るくハキハキとした声、語尾が上がり気味",
    )
    parser.add_argument("--language", type=str, default="Japanese")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    parser.add_argument("--output", type=str, default="output/voice_design.wav")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    print(f"モデルをロード中: {args.model}")
    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )

    print(f"声質指示: {args.instruct}")
    print(f"テキスト: {args.text}")

    wavs, sr = model.generate_voice_design(
        text=args.text,
        language=args.language,
        instruct=args.instruct,
    )

    sf.write(args.output, wavs[0], sr)
    print(f"音声を保存しました: {args.output}")


if __name__ == "__main__":
    main()
