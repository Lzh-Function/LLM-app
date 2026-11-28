#!/usr/bin/env bash
# 現在使用するモデルの画像用エンコーダーを取得。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

download() {
    local repo="$1" target="models/$2" file="$3"
    [[ -d "$target" ]] || target="$2"
    mkdir -p "$target/models"
    if [[ -s "$target/models/$file" ]]; then
        echo "取得済み: $target/models/$file"
        return
    fi
    curl --fail --location --retry 3 --continue-at - \
        "https://huggingface.co/$repo/resolve/main/$file" \
        --output "$target/models/$file.part"
    mv "$target/models/$file.part" "$target/models/$file"
}

download unsloth/Qwen3.5-9B-GGUF qwen3.5-9b mmproj-F16.gguf
download unsloth/gemma-4-26B-A4B-it-GGUF gemma4-26b-a4b mmproj-F16.gguf
download prism-ml/Ternary-Bonsai-2-27B-gguf ternary-bonsai-2-27b-abliterated Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf
