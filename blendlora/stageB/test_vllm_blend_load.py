# Stage B test: can vllm_blend (vLLM 0.4.1 fork) load a Llama-3.2-1B-Instruct-architecture model?
import os, traceback
from vllm import LLM, SamplingParams
path = os.environ.get("MODEL_PATH", "/root/blendlora/models/Llama-3.2-1B-Instruct")
try:
    llm = LLM(model=path, dtype="half", gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.2")), enforce_eager=True)
    print("LOADED"); print(llm.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=8))[0].outputs[0].text)
except Exception as e:
    traceback.print_exc(); print("FAILED:", type(e).__name__, e)
