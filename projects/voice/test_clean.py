#!/usr/bin/env python3
"""测试 TTS 文本清理"""
import re

def clean_tts_text(text):
    # 去掉括号及其内的英文内容
    text = re.sub(r'[（(][^)）]*[a-zA-Z][^)）]*[)）]', '', text)
    # 去掉纯英文行
    lines = text.split('\n')
    lines = [l for l in lines if not re.match(r'^[a-zA-Z0-9\s.,!?;:\'"-]+$', l)]
    text = '\n'.join(lines)
    # 去掉孤立的英文单词
    text = re.sub(r'\s[a-zA-Z]{2,}\s', ' ', text)
    text = re.sub(r'^[a-zA-Z]{2,}\s', '', text)
    text = re.sub(r'\s[a-zA-Z]{2,}$', '', text)
    # 清理多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# 测试用例 1: LLM 典型回复
t1 = '"因为"是一个连词，用于连接句子的两个部分。(Because he was late, we did not go.)'
print(f"IN:  [{t1}]")
print(f"OUT: [{clean_tts_text(t1)}]")

# 测试用例 2: 中英混写
t2 = "Hello world 今天天气不错 Test 我们去吃饭吧."
print(f"IN:  [{t2}]")
print(f"OUT: [{clean_tts_text(t2)}]")

# 测试用例 3: 纯中文
t3 = "正在进行系统测试，暂时无法提供服务。"
print(f"IN:  [{t3}]")
print(f"OUT: [{clean_tts_text(t3)}]")
