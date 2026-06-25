"""Base: 3秒の参照音声からボイスクローンで音声生成"""

import argparse
from pathlib import Path

import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel


def transcribe_with_whisper(audio_path: str, whisper_model: str = "small") -> str:
    """faster-whisperで参照音声を文字起こし"""
    from faster_whisper import WhisperModel

    print(f"Whisper ({whisper_model}) で文字起こし中: {audio_path}")
    model = WhisperModel(whisper_model, device="cuda", compute_type="float16")
    segments, _ = model.transcribe(audio_path, language="ja")
    text = "".join(seg.text for seg in segments)
    print(f"文字起こし結果: {text}")
    return text


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS ボイスクローン サンプル")
    parser.add_argument("--text", type=str, default="これは私の声をクローンしたAIが話しています。")
    parser.add_argument("--ref-audio", type=str, required=True, help="参照音声ファイル（3秒以上推奨）")
    parser.add_argument("--ref-text", type=str, default=None, help="参照音声のテキスト（省略時はWhisperで自動生成）")
    parser.add_argument("--whisper-model", type=str, default="small",
                        choices=["tiny", "base", "small", "medium", "large-v3"])
    parser.add_argument("--language", type=str, default="Japanese")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--output", type=str, default="output/voice_clone.wav")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    ref_text = args.ref_text
    if ref_text is None:
        ref_text = transcribe_with_whisper(args.ref_audio, args.whisper_model)

    print(f"モデルをロード中: {args.model}")
    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )

    print(f"参照音声: {args.ref_audio}")
    print(f"参照テキスト: {ref_text}")
    print(f"生成テキスト: {args.text}")

    wavs, sr = model.generate_voice_clone(
        text=args.text,
        language=args.language,
        ref_audio=args.ref_audio,
        ref_text=ref_text,
    )

    sf.write(args.output, wavs[0], sr)
    print(f"音声を保存しました: {args.output}")


if __name__ == "__main__":
    main()
