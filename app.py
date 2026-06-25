"""Qwen3-TTS Gradio WebUI - 3つのモード（CustomVoice / VoiceDesign / VoiceClone）を統合"""

import argparse
import datetime
import json
import shutil
from pathlib import Path

import gradio as gr
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

PRESETS_DIR = Path("presets")
for sub in ["custom_voice", "voice_design", "voice_clone", "voice_clone/ref_audio"]:
    (PRESETS_DIR / sub).mkdir(parents=True, exist_ok=True)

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


# --- プリセット管理 ---

def list_presets(category: str) -> list[str]:
    preset_dir = PRESETS_DIR / category
    return sorted(p.stem for p in preset_dir.glob("*.json"))


def save_preset(category: str, name: str, data: dict) -> None:
    path = PRESETS_DIR / category / f"{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_preset(category: str, name: str) -> dict | None:
    path = PRESETS_DIR / category / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def delete_preset(category: str, name: str) -> None:
    path = PRESETS_DIR / category / f"{name}.json"
    if path.exists():
        path.unlink()
    ref_audio = PRESETS_DIR / "voice_clone" / "ref_audio" / f"{name}.wav"
    if ref_audio.exists():
        ref_audio.unlink()


def refresh_preset_dropdown(category: str):
    choices = list_presets(category)
    return gr.update(choices=choices, value=choices[0] if choices else None)


# --- CustomVoice ---

def save_cv_preset(name, text, speaker, instruct, language, model_key):
    if not name.strip():
        raise gr.Error("プリセット名を入力してください")
    save_preset("custom_voice", name.strip(), {
        "text": text, "speaker": speaker, "instruct": instruct,
        "language": language, "model": model_key,
    })
    gr.Info(f"プリセット「{name}」を保存しました")
    return refresh_preset_dropdown("custom_voice")


def load_cv_preset(name):
    if not name:
        raise gr.Error("プリセットを選択してください")
    data = load_preset("custom_voice", name)
    if data is None:
        raise gr.Error("プリセットが見つかりません")
    return data["text"], data["speaker"], data["instruct"], data["language"], data["model"]


def delete_cv_preset(name):
    if not name:
        raise gr.Error("プリセットを選択してください")
    delete_preset("custom_voice", name)
    gr.Info(f"プリセット「{name}」を削除しました")
    return refresh_preset_dropdown("custom_voice")


def generate_custom_voice(text, speaker, instruct, language, model_key):
    if not text.strip():
        raise gr.Error("テキストを入力してください")

    model = get_model(model_key)
    wavs, sr = model.generate_custom_voice(
        text=text, language=language, speaker=speaker, instruct=instruct,
    )
    return save_audio(wavs, sr, "custom_voice")


# --- VoiceDesign ---

def save_vd_preset(name, text, instruct, language, model_key):
    if not name.strip():
        raise gr.Error("プリセット名を入力してください")
    save_preset("voice_design", name.strip(), {
        "text": text, "instruct": instruct,
        "language": language, "model": model_key,
    })
    gr.Info(f"プリセット「{name}」を保存しました")
    return refresh_preset_dropdown("voice_design")


def load_vd_preset(name):
    if not name:
        raise gr.Error("プリセットを選択してください")
    data = load_preset("voice_design", name)
    if data is None:
        raise gr.Error("プリセットが見つかりません")
    return data["text"], data["instruct"], data["language"], data["model"]


def delete_vd_preset(name):
    if not name:
        raise gr.Error("プリセットを選択してください")
    delete_preset("voice_design", name)
    gr.Info(f"プリセット「{name}」を削除しました")
    return refresh_preset_dropdown("voice_design")


def generate_voice_design(text, instruct, language, model_key):
    if not text.strip():
        raise gr.Error("テキストを入力してください")
    if not instruct.strip():
        raise gr.Error("声質の説明を入力してください")

    model = get_model(model_key)
    wavs, sr = model.generate_voice_design(
        text=text, language=language, instruct=instruct,
    )
    return save_audio(wavs, sr, "voice_design")


# --- VoiceClone ---

def save_vc_preset(name, text, ref_audio, ref_text, language, model_key, whisper_model):
    if not name.strip():
        raise gr.Error("プリセット名を入力してください")
    if ref_audio is None:
        raise gr.Error("参照音声をアップロードしてからプリセットを保存してください")

    safe_name = name.strip()
    ref_dest = PRESETS_DIR / "voice_clone" / "ref_audio" / f"{safe_name}.wav"
    shutil.copy2(ref_audio, ref_dest)

    save_preset("voice_clone", safe_name, {
        "text": text, "ref_audio": str(ref_dest), "ref_text": ref_text,
        "language": language, "model": model_key, "whisper_model": whisper_model,
    })
    gr.Info(f"プリセット「{safe_name}」を保存しました（参照音声含む）")
    return refresh_preset_dropdown("voice_clone")


def load_vc_preset(name):
    if not name:
        raise gr.Error("プリセットを選択してください")
    data = load_preset("voice_clone", name)
    if data is None:
        raise gr.Error("プリセットが見つかりません")
    ref_audio = data["ref_audio"] if Path(data["ref_audio"]).exists() else None
    return (data["text"], ref_audio, data["ref_text"],
            data["language"], data["model"], data.get("whisper_model", "small"))


def delete_vc_preset(name):
    if not name:
        raise gr.Error("プリセットを選択してください")
    delete_preset("voice_clone", name)
    gr.Info(f"プリセット「{name}」を削除しました")
    return refresh_preset_dropdown("voice_clone")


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
        text=text, language=language, ref_audio=ref_audio, ref_text=ref_text,
    )
    return save_audio(wavs, sr, "voice_clone")


# --- UI構築 ---

def _preset_controls(category: str, label_prefix: str):
    """プリセット操作UIブロックを生成して (dropdown, name_input, save_btn, load_btn, delete_btn) を返す"""
    with gr.Accordion(f"{label_prefix}プリセット管理", open=False):
        preset_dropdown = gr.Dropdown(
            choices=list_presets(category),
            label="保存済みプリセット",
            interactive=True,
        )
        preset_name = gr.Textbox(label="プリセット名", placeholder="名前を入力して保存")
        with gr.Row():
            save_btn = gr.Button("保存", size="sm")
            load_btn = gr.Button("読込", size="sm")
            delete_btn = gr.Button("削除", size="sm", variant="stop")
    return preset_dropdown, preset_name, save_btn, load_btn, delete_btn


def build_ui():
    with gr.Blocks(title="Qwen3-TTS サンプル", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Qwen3-TTS 音声合成デモ")
        gr.Markdown("Qwen3-TTSの3つのモード（CustomVoice / VoiceDesign / VoiceClone）を試せるWebUIです。")

        # === CustomVoice タブ ===
        with gr.Tab("CustomVoice（プリセット話者）"):
            gr.Markdown("### プリセット話者 + 感情・抑揚制御")
            with gr.Row():
                with gr.Column():
                    cv_model = gr.Dropdown(
                        ["CustomVoice 1.7B", "CustomVoice 0.6B"],
                        value="CustomVoice 1.7B", label="モデル",
                    )
                    cv_text = gr.Textbox(
                        label="読み上げテキスト",
                        placeholder="本日は、最新のAI技術についてご紹介します。", lines=3,
                    )
                    cv_speaker = gr.Dropdown(SPEAKERS, value="Ono_Anna", label="話者")
                    cv_language = gr.Dropdown(LANGUAGES, value="Japanese", label="言語")
                    cv_instruct = gr.Textbox(
                        label="感情・抑揚の指示",
                        placeholder="落ち着いた、プロフェッショナルな口調で", lines=2,
                    )
                    cv_p_dd, cv_p_name, cv_p_save, cv_p_load, cv_p_del = _preset_controls("custom_voice", "CustomVoice ")
                    cv_btn = gr.Button("音声を生成", variant="primary")
                with gr.Column():
                    cv_output = gr.Audio(label="生成結果", type="filepath")

            cv_btn.click(
                generate_custom_voice,
                inputs=[cv_text, cv_speaker, cv_instruct, cv_language, cv_model],
                outputs=cv_output,
            )
            cv_p_save.click(
                save_cv_preset,
                inputs=[cv_p_name, cv_text, cv_speaker, cv_instruct, cv_language, cv_model],
                outputs=cv_p_dd,
            )
            cv_p_load.click(load_cv_preset, inputs=cv_p_dd,
                            outputs=[cv_text, cv_speaker, cv_instruct, cv_language, cv_model])
            cv_p_del.click(delete_cv_preset, inputs=cv_p_dd, outputs=cv_p_dd)

        # === VoiceDesign タブ ===
        with gr.Tab("VoiceDesign（声質設計）"):
            gr.Markdown("### 自然言語で声質を自由に設計")
            with gr.Row():
                with gr.Column():
                    vd_model = gr.Dropdown(
                        ["VoiceDesign 1.7B"], value="VoiceDesign 1.7B", label="モデル",
                    )
                    vd_text = gr.Textbox(
                        label="読み上げテキスト",
                        placeholder="やったー！レベルアップだ！", lines=3,
                    )
                    vd_language = gr.Dropdown(LANGUAGES, value="Japanese", label="言語")
                    vd_instruct = gr.Textbox(
                        label="声質の説明（自然言語）",
                        placeholder="14歳の元気な少女、明るくハキハキとした声、語尾が上がり気味", lines=3,
                    )
                    vd_p_dd, vd_p_name, vd_p_save, vd_p_load, vd_p_del = _preset_controls("voice_design", "VoiceDesign ")
                    vd_btn = gr.Button("音声を生成", variant="primary")
                with gr.Column():
                    vd_output = gr.Audio(label="生成結果", type="filepath")

            vd_btn.click(
                generate_voice_design,
                inputs=[vd_text, vd_instruct, vd_language, vd_model],
                outputs=vd_output,
            )
            vd_p_save.click(
                save_vd_preset,
                inputs=[vd_p_name, vd_text, vd_instruct, vd_language, vd_model],
                outputs=vd_p_dd,
            )
            vd_p_load.click(load_vd_preset, inputs=vd_p_dd,
                            outputs=[vd_text, vd_instruct, vd_language, vd_model])
            vd_p_del.click(delete_vd_preset, inputs=vd_p_dd, outputs=vd_p_dd)

        # === VoiceClone タブ ===
        with gr.Tab("VoiceClone（ボイスクローン）"):
            gr.Markdown("### 3秒の参照音声から声質をクローン")
            with gr.Row():
                with gr.Column():
                    vc_model = gr.Dropdown(
                        ["Base 1.7B", "Base 0.6B"], value="Base 1.7B", label="モデル",
                    )
                    vc_text = gr.Textbox(
                        label="読み上げテキスト",
                        placeholder="これは私の声をクローンしたAIが話しています。", lines=3,
                    )
                    vc_language = gr.Dropdown(LANGUAGES, value="Japanese", label="言語")
                    vc_ref_audio = gr.Audio(label="参照音声（3秒以上推奨）", type="filepath")
                    with gr.Row():
                        vc_whisper_model = gr.Dropdown(
                            ["tiny", "base", "small", "medium", "large-v3"],
                            value="small", label="Whisperモデル",
                        )
                        vc_transcribe_btn = gr.Button("Whisperで文字起こし")
                    vc_ref_text = gr.Textbox(
                        label="参照テキスト（参照音声の内容）",
                        placeholder="こんにちは、テスト録音です。", lines=2,
                    )
                    vc_p_dd, vc_p_name, vc_p_save, vc_p_load, vc_p_del = _preset_controls("voice_clone", "VoiceClone ")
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
            vc_p_save.click(
                save_vc_preset,
                inputs=[vc_p_name, vc_text, vc_ref_audio, vc_ref_text, vc_language, vc_model, vc_whisper_model],
                outputs=vc_p_dd,
            )
            vc_p_load.click(load_vc_preset, inputs=vc_p_dd,
                            outputs=[vc_text, vc_ref_audio, vc_ref_text, vc_language, vc_model, vc_whisper_model])
            vc_p_del.click(delete_vc_preset, inputs=vc_p_dd, outputs=vc_p_dd)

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
