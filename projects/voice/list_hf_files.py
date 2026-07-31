#!/usr/bin/env python3
"""查看 HF 仓库文件列表"""
import json, urllib.request, sys

repo = sys.argv[1] if len(sys.argv) > 1 else "ayousanz/piper-plus-tsukuyomi-chan"
url = f"https://hf-mirror.com/api/models/{repo}"

try:
    resp = urllib.request.urlopen(url, timeout=30)
    data = json.loads(resp.read())
    for f in data.get("siblings", []):
        fn = f.get("rfilename", "")
        size = f.get("size", 0)
        print(f"{size:>10}  {fn}")
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)
