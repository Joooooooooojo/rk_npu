"""
YOLO11n INT8 量化转换脚本 (改进版)
ONNX -> RKNN (INT8) for RK3576
"""
import os
import cv2
import numpy as np
from rknn.api import RKNN

# 配置
ONNX_MODEL = '/home/medeli/RK-AI/projects/docs/yolo/yolo11n-nosigmoid.onnx'
OUTPUT_RKNN = '/home/medeli/RK-AI/projects/docs/yolo/yolo11n-rk3576-int8.rknn'
DATASET_DIR = '/home/medeli/RK-AI/projects/docs/yolo/calibration_dataset'
TARGET_PLATFORM = 'rk3576'
IMG_SIZE = 640
NUM_CALIB = 200  # 增加校准图片数量

# 准备校准数据集
def prepare_dataset():
    os.makedirs(DATASET_DIR, exist_ok=True)

    # 收集可用图片
    image_sources = [
        '/home/medeli/RK-AI/rknn-llm/examples/multimodal_model_demo/data/datasets',
        '/home/medeli/RK-AI/projects/docs/yolo',
    ]

    images = []
    for src in image_sources:
        if os.path.isdir(src):
            for f in os.listdir(src):
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    images.append(os.path.join(src, f))

    print(f"找到 {len(images)} 张图片")

    # 随机选择并预处理
    np.random.seed(42)
    np.random.shuffle(images)

    count = 0
    for img_path in images[:NUM_CALIB * 3]:
        try:
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            out_path = os.path.join(DATASET_DIR, f'calib_{count:04d}.jpg')
            cv2.imwrite(out_path, img)
            count += 1
            if count >= NUM_CALIB:
                break
        except Exception as e:
            continue

    print(f"校准数据集: {count} 张图片 -> {DATASET_DIR}")
    return count

# 生成 dataset.txt
def gen_dataset_txt():
    txt_path = os.path.join(DATASET_DIR, 'dataset.txt')
    with open(txt_path, 'w') as f:
        for fname in sorted(os.listdir(DATASET_DIR)):
            if fname.endswith('.jpg'):
                f.write(os.path.join(DATASET_DIR, fname) + '\n')
    print(f"生成 dataset.txt: {txt_path}")
    return txt_path

# 转换
def convert():
    rknn = RKNN(verbose=True)

    # 配置 - 使用 w8a8 量化（权重和激活都 8-bit）
    print("配置 RKNN 模型...")
    ret = rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=TARGET_PLATFORM,
        optimization_level=3,  # 最激进的优化
        quantized_dtype='w8a8',  # 权重和激活都 8-bit
        output_optimize=True,  # 优化输出
        single_core_mode=False,  # 使用多核
        model_pruning=True,  # 启用模型剪枝
        sparse_infer=True,  # 启用稀疏推理
    )
    if ret != 0:
        print(f"config failed: {ret}")
        return False

    # 加载 ONNX
    print(f"加载 ONNX: {ONNX_MODEL}")
    ret = rknn.load_onnx(model=ONNX_MODEL)
    if ret != 0:
        print(f"load_onnx failed: {ret}")
        return False

    # 构建模型 (混合精度量化)
    dataset_txt = gen_dataset_txt()
    print(f"开始混合精度量化构建 (校准数据: {dataset_txt})...")
    ret = rknn.build(
        do_quantization=True,
        dataset=dataset_txt,
        auto_hybrid=True,  # 自动混合精度
    )
    if ret != 0:
        print(f"build failed: {ret}")
        return False

    # 导出
    print(f"导出 RKNN: {OUTPUT_RKNN}")
    ret = rknn.export_rknn(OUTPUT_RKNN)
    if ret != 0:
        print(f"export failed: {ret}")
        return False

    rknn.release()
    print(f"\nINT8 模型已生成: {OUTPUT_RKNN}")
    size_mb = os.path.getsize(OUTPUT_RKNN) / 1024 / 1024
    print(f"模型大小: {size_mb:.1f} MB")
    return True

if __name__ == '__main__':
    n = prepare_dataset()
    if n > 0:
        convert()
