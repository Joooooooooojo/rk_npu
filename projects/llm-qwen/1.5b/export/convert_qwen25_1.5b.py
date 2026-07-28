from rkllm.api import RKLLM

rkllm = RKLLM()

print("Loading Qwen2.5-1.5B-Instruct model...")
ret = rkllm.load_huggingface(
    model="./Qwen2.5-1.5B-Instruct",
    device='cpu',
    dtype='float32'
)
if ret != 0:
    print('Load model failed!')
    exit(ret)

print("Building RKLLM model with W8A8 quantization for RK3576...")
ret = rkllm.build(
    do_quantization=True,
    optimization_level=3,
    quantized_dtype='w8a8',
    quantized_algorithm='normal',
    target_platform='rk3576',
    num_npu_core=2,
    dataset="./data_quant_1.5b.json",
    max_context=8192
)
if ret != 0:
    print('Build model failed!')
    exit(ret)

print("Exporting RKLLM model...")
ret = rkllm.export_rkllm("Qwen2.5-1.5B-Instruct_W8A8_RK3576.rkllm")
if ret != 0:
    print('Export model failed!')
    exit(ret)

print("Model conversion completed successfully!")
