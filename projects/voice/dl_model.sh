#!/bin/bash
# Download piper-plus tsukuyomi-chan model files
cd /root/voice/tts/models || exit 1

BASE="https://hf-mirror.com/ayousanz/piper-plus-tsukuyomi-chan/resolve/main"

# Try known config file names
for f in config.json model_config.json tsukuyomi-chan-6lang-fp16.json tsukuyomi-chan-6lang.json; do
    echo "Trying: $f"
    wget -q --timeout=15 "$BASE/$f" -O "$f" 2>&1
    if [ -s "$f" ]; then
        echo "  GOT IT: $(wc -c < "$f") bytes"
        break
    fi
done

echo
ls -lh *.json 2>/dev/null
