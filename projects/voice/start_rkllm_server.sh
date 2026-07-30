#!/bin/bash
# RKLLM-Server 启动脚本 - 用于 RK3576 开发板
# 用法: ./start_rkllm_server.sh [port]

PORT=${1:-8080}
MODEL_DIR=/root/voice/llm
MODEL_PATH=$MODEL_DIR/qwen_z_W8A8_RK3576.rkllm
SERVER_SCRIPT=$MODEL_DIR/flask_server.py
LOG_DIR=/root/voice/logs

# 确保日志目录存在
mkdir -p $LOG_DIR

# 固定 NPU/CPU/DDR 频率
echo "[INFO] Fixing frequencies..."
bash $MODEL_DIR/fix_freq_rk3576.sh

# 设置库路径
export LD_LIBRARY_PATH=$MODEL_DIR:$LD_LIBRARY_PATH

# 启动 Flask 服务
echo "[INFO] Starting RKLLM-Server on port $PORT..."
echo "[INFO] Model: $MODEL_PATH"
echo "[INFO] Logs: $LOG_DIR/rkllm_server.log"

cd $MODEL_DIR
python3 flask_server.py \
    --rkllm_model_path $MODEL_PATH \
    --target_platform rk3576 \
    2>&1 | tee -a $LOG_DIR/rkllm_server.log
