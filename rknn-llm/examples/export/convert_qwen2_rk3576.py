from rkllm.api import RKLLM

rkllm = RKLLM()

print("Loading Qwen2-0.5B-Instruct model...")
rkllm.load_huggingface(
    model="./Qwen2-0.5B-Instruct"
)

print("Building RKLLM model with W8A8 quantization for RK3576...")
rkllm.build(
    do_quantization=True,
    optimization_level=3,
    quantized_dtype='w8a8',
    target_platform='rk3576',
    num_npu_core=2
)

print("Exporting RKLLM model...")
rkllm.export_rkllm("Qwen2-0.5B-Instruct_W8A8_RK3576.rkllm")

print("Model conversion completed successfully!")
