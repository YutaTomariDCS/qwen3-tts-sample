"""Qwen3-TTS Gradio WebUI - 3つのモード（CustomVoice / VoiceDesign / VoiceClone）を統合"""

import argparse
import datetime
from pathlib import Path

import gradio as gr
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

SPEAKERS = [
    "Ono_Anna", "Feng_Qiang", "Emily_Johnson", "Kim_Minjun",
    "Schneider_Hans", "Dubois_Marie", "Ivanov_Alexei",
    "Silva_Carlos", "Rossi_Marco",
]

LANGUAGES = [
    "Japanese", "Chinese", "English", "Korean",
    "German", "French", "Russian", "Portuguese", "Spanish", "Italian",
]

MODEL_CONFIGS = {
    "CustomVoice 1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "CustomVoice 0.6B": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "VoiceDesign 1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "Base 1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "Base 0.6B": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
}

loaded_models = {}


def get_model(model_key: str) -> Qwen3TTSModel:
    if model_key not in loaded_models:
        model_name = MODEL_CONFIGS[model_key]
        print(f"モデルをロード中: {model_name}")
        loaded_models[model_key] = Qwen3TTSModel.from_pretrained(
            model_name,
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )
        print(f"モデルロード完了: {model_name}")
    return loaded_models[model_key]


def save_audio(wavs, sr, prefix: str) -> str:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"{prefix}_{timestamp}.wav"
    sf.write(str(path), wavs[0], sr)
    return str(path)


def generate_custom_voice(text, speaker, instruct, language, model_key):
    if not text.strip():
        raise gr.Error("テキストを入力してください")

    model = get_model(model_key)
    wavs, sr = model.generate_custom_voice(
        text=text,
        language=language,
        speaker=speaker,
        instruct=instruct,
    )
    path = save_audio(wavs, sr, "custom_voice")
    return path


def generate_voice_design(text, instruct, language, model_key):
    if not text.strip():
        raise gr.Error("テキストを入力してください")
    if not instruct.strip():
        raise gr.Error("声質の説明を入力してください")

    model = get_model(model_key)
    wavs, sr = model.generate_voice_design(
        text=text,
        language=language,
        instruct=instruct,
    )
    path = save_audio(wavs, sr, "voice_design")
    return path


def transcribe_audio(audio_path, whisper_model_size):
    if audio_path is None:
        raise gr.Error("参照音声をアップロードしてください")

    from faster_whisper import WhisperModel

    model = WhisperModel(whisper_model_size, device="cuda", compute_type="float16")
    segments, _ = model.transcribe(audio_path, language="ja")
    return "".join(seg.text for seg in segments)


def generate_voice_clone(text, ref_audio, ref_text, language, model_key):
    if not text.strip():
        raise gr.Error("テキストを入力してください")
    if ref_audio is None:
        raise gr.Error("参照音声をアップロードしてください")
    if not ref_text.strip():
        raise gr.Error("参照テキストを入力してください（Whisper文字起こしボタンで自動生成可）")

    model = get_model(model_key)
    wavs, sr = model.generate_voice_clone(
        text=text,
        language=language,
        ref_audio=ref_audio,
        ref_text=ref_text,
    )
    path = save_audio(wavs, sr, "voice_clone")
    return path


def build_ui():
    with gr.Blocks(title="Qwen3-TTS サンプル", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Qwen3-TTS 音声合成デモ")
        gr.Markdown("Qwen3-TTSの3つのモード（CustomVoice / VoiceDesign / VoiceClone）を試せるWebUIです。")

        with gr.Tab("CustomVoice（プリセット話者）"):
            gr.Markdown("### プリセット話者 + 感情・抑揚制御")
            with gr.Row():
                with gr.Column():
                    cv_model = gr.Dropdown(
                        ["CustomVoice 1.7B", "CustomVoice 0.6B"],
                        value="CustomVoice 1.7B",
                        label="モデル",
                    )
                    cv_text = gr.Textbox(
                        label="読み上げテキスト",
                        placeholder="本日は、最新のAI技術についてご紹介します。",
                        lines=3,
                    )
                    cv_speaker = gr.Dropdown(SPEAKERS, value="Ono_Anna", label="話者")
                    cv_language = gr.Dropdown(LANGUAGES, value="Japanese", label="言語")
                    cv_instruct = gr.Textbox(
                        label="感情・抑揚の指示",
                        placeholder="落ち着いた、プロフェッショナルな口調で",
                        lines=2,
                    )
                    cv_btn = gr.Button("音声を生成", variant="primary")
                with gr.Column():
                    cv_output = gr.Audio(label="生成結果", type="filepath")
            cv_btn.click(
                generate_custom_voice,
                inputs=[cv_text, cv_speaker, cv_instruct, cv_language, cv_model],
                outputs=cv_output,
            )

        with gr.Tab("VoiceDesign（声質設計）"):
            gr.Markdown("### 自然言語で声質を自由に設計")
            with gr.Row():
                with gr.Column():
                    vd_model = gr.Dropdown(
                        ["VoiceDesign 1.7B"],
                        value="VoiceDesign 1.7B",
                        label="モデル",
                    )
                    vd_text = gr.Textbox(
                        label="読み上げテキスト",
                        placeholder="やったー！レベルアップだ！",
                        lines=3,
                    )
                    vd_language = gr.Dropdown(LANGUAGES, value="Japanese", label="言語")
                    vd_instruct = gr.Textbox(
                        label="声質の説明（自然言語）",
                        placeholder="14歳の元気な少女、明るくハキハキとした声、語尾が上がり気味",
                        lines=3,
                    )
                    vd_btn = gr.Button("音声を生成", variant="primary")
                with gr.Column():
                    vd_output = gr.Audio(label="生成結果", type="filepath")
            vd_btn.click(
                generate_voice_design,
                inputs=[vd_text, vd_instruct, vd_language, vd_model],
                outputs=vd_output,
            )

        with gr.Tab("VoiceClone（ボイスクローン）"):
            gr.Markdown("### 3秒の参照音声から声質をクローン")
            with gr.Row():
                with gr.Column():
                    vc_model = gr.Dropdown(
                        ["Base 1.7B", "Base 0.6B"],
                        value="Base 1.7B",
                        label="モデル",
                    )
                    vc_text = gr.Textbox(
                        label="読み上げテキスト",
                        placeholder="これは私の声をクローンしたAIが話しています。",
                        lines=3,
                    )
                    vc_language = gr.Dropdown(LANGUAGES, value="Japanese", label="言語")
                    vc_ref_audio = gr.Audio(label="参照音声（3秒以上推奨）", type="filepath")
                    with gr.Row():
                        vc_whisper_model = gr.Dropdown(
                            ["tiny", "base", "small", "medium", "large-v3"],
                            value="small",
                            label="Whisperモデル",
                        )
                        vc_transcribe_btn = gr.Button("Whisperで文字起こし")
                    vc_ref_text = gr.Textbox(
                        label="参照テキスト（参照音声の内容）",
                        placeholder="こんにちは、テスト録音です。",
                        lines=2,
                    )
                    vc_btn = gr.Button("音声を生成", variant="primary")
                with gr.Column():
                    vc_output = gr.Audio(label="生成結果", type="filepath")

            vc_transcribe_btn.click(
                transcribe_audio,
                inputs=[vc_ref_audio, vc_whisper_model],
                outputs=vc_ref_text,
            )
            vc_btn.click(
                generate_voice_clone,
                inputs=[vc_text, vc_ref_audio, vc_ref_text, vc_language, vc_model],
                outputs=vc_output,
            )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS Gradio WebUI")
    parser.add_argument("--ip", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--share", action="store_true", help="Gradio共有リンクを生成")
    args = parser.parse_args()

    demo = build_ui()
    demo.launch(server_name=args.ip, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
