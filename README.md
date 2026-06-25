# Qwen3-TTS サンプルプロジェクト

Alibaba Cloud Qwenチームの音声合成AI「Qwen3-TTS」を試すためのサンプルプロジェクトです。

3つのモードを Gradio WebUI とコマンドラインスクリプトで利用できます。

| モード | 機能 | 用途例 |
|--------|------|--------|
| **CustomVoice** | 9種プリセット話者 + 感情制御 | ナレーション、朗読 |
| **VoiceDesign** | 自然言語で声質を設計 | ゲームキャラクター、創作 |
| **VoiceClone** | 3秒の参照音声から声質クローン | 自分の声の複製 |

## 動作環境

| 項目 | 要件 |
|------|------|
| OS | Windows 10/11, Linux |
| GPU | NVIDIA CUDA対応（RTX 30シリーズ以降推奨） |
| Python | 3.10 以上 |
| VRAM | 8GB 以上推奨 |

## セットアップ

```bash
git clone <this-repo>
cd qwen3-tts-sample

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### FlashAttention 2（オプション・高速化）

```bash
pip install flash-attn --no-build-isolation
```

## 使い方

### WebUI（Gradio）

```bash
python app.py
# ブラウザで http://localhost:8000 にアクセス
```

オプション:
- `--port 8080` : ポート変更
- `--share` : Gradio共有リンクを生成

### コマンドラインスクリプト

#### CustomVoice（プリセット話者 + 感情制御）

```bash
python examples/custom_voice.py \
  --text "本日は、最新のAI技術についてご紹介します。" \
  --speaker Ono_Anna \
  --instruct "落ち着いた、プロフェッショナルな口調で"
```

#### VoiceDesign（自然言語で声質設計）

```bash
python examples/voice_design.py \
  --text "やったー！レベルアップだ！" \
  --instruct "14歳の元気な少女、明るくハキハキとした声、語尾が上がり気味"
```

#### VoiceClone（ボイスクローン）

```bash
# 参照テキストを手動指定
python examples/voice_clone.py \
  --ref-audio my_voice.wav \
  --ref-text "こんにちは、テスト録音です。" \
  --text "これは私の声をクローンしたAIが話しています。"

# Whisperで参照テキストを自動生成
python examples/voice_clone.py \
  --ref-audio my_voice.wav \
  --text "これは私の声をクローンしたAIが話しています。"
```

## 利用可能な話者（CustomVoice）

Ono_Anna, Feng_Qiang, Emily_Johnson, Kim_Minjun, Schneider_Hans, Dubois_Marie, Ivanov_Alexei, Silva_Carlos, Rossi_Marco

## 対応言語

Japanese, Chinese, English, Korean, German, French, Russian, Portuguese, Spanish, Italian

## トラブルシューティング

| エラー | 対処法 |
|--------|--------|
| `CUDA out of memory` | 0.6Bモデルを使用、またはFlashAttention 2を導入 |
| `Model not found` | Hugging Face Hubでモデル名を確認 |
| `faster-whisper not found` | `pip install faster-whisper` |

## 参考

- [Qwen3-TTS 公式リポジトリ](https://github.com/QwenLM/Qwen3-TTS)
- [技術レポート](https://arxiv.org/abs/2601.15621)
- [Hugging Face モデル](https://huggingface.co/collections/Qwen/qwen3-tts)
- [日本語フォーク版](https://github.com/hiroki-abe-58/Qwen3-TTS-JP)
