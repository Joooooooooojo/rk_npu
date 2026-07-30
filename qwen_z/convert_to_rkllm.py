from rkllm.api import RKLLM
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''

modelpath = '/home/medeli/RK-AI/qwen_z'
dataset = '/home/medeli/RK-AI/projects/llm-qwen/1.5b/export/data_quant_1.5b.json'

llm = RKLLM()

# Load model
# device options ['cpu', 'cuda']
# dtype options ['float32', 'float16', 'bfloat16']
ret = llm.load_huggingface(model=modelpath, model_lora=None,
                           device='cpu', dtype="float16",
                           custom_config=None, load_weight=True)
if ret != 0:
    print(f'Load model failed! ret={ret}')
    exit(ret)
print('Model loaded successfully.')

# Build model
target_platform = "RK3576"
optimization_level = 1
quantized_dtype = "W8A8"
quantized_algorithm = "normal"
num_npu_core = 2  # RK3576 has 2 NPU cores

ret = llm.build(do_quantization=True,
                optimization_level=optimization_level,
                quantized_dtype=quantized_dtype,
                quantized_algorithm=quantized_algorithm,
                target_platform=target_platform,
                num_npu_core=num_npu_core,
                extra_qparams=None,
                dataset=dataset,
                hybrid_rate=0,
                max_context=4096)
if ret != 0:
    print(f'Build model failed! ret={ret}')
    exit(ret)
print('Model built successfully.')

# Export rkllm model
output_name = f"qwen_z_W8A8_{target_platform}.rkllm"
ret = llm.export_rkllm(os.path.join(modelpath, output_name))
if ret != 0:
    print(f'Export model failed! ret={ret}')
    exit(ret)

print(f'Model exported to: {os.path.join(modelpath, output_name)}')
