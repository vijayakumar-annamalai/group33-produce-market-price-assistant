"""Verify local LLM inference in BITS Prayogshala."""

import json
import time
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

print("=" * 60)
print("AgriPrice AI - Group 33")
print("Local LLM Verification")
print("=" * 60)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("BF16 supported:", torch.cuda.is_bf16_supported())

dtype = (
    torch.bfloat16
    if torch.cuda.is_bf16_supported()
    else torch.float16
)

print("Model:", MODEL_ID)
print("Precision:", dtype)

start = time.perf_counter()

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=dtype,
    device_map={"": 0},
)

model.eval()
torch.cuda.synchronize()

load_time = time.perf_counter() - start

print(f"Model loading time: {load_time:.2f} seconds")

messages = [
    {
        "role": "system",
        "content": (
            "You are a natural language understanding module "
            "for an agricultural market price assistant. "
            "Extract the user's intent, crop, grade and markets. "
            "Return only a valid JSON object. "
            "Use compare_prices or get_price as the intent. "
            "Use null for missing values. "
            "Do not generate market prices."
        )
    },
    {
        "role": "user",
        "content": (
            "Compare Grade A tomato prices "
            "in Pune and Nashik."
        )
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to("cuda:0")

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start = time.perf_counter()

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

torch.cuda.synchronize()

inference_time = time.perf_counter() - start

generated_tokens = output[
    0, inputs["input_ids"].shape[1]:
]

response = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
).strip()

peak_memory = (
    torch.cuda.max_memory_allocated() / 1024**3
)

print("\nUser query:")
print(messages[1]["content"])

print("\nModel response:")
print(response)

try:
    parsed = json.loads(response)
    print("\nJSON validation: PASSED")
    print(json.dumps(parsed, indent=2))
except json.JSONDecodeError:
    print("\nJSON validation: FAILED")

print("\nPerformance metrics:")
print(f"Inference time: {inference_time:.2f} seconds")
print(f"Generated tokens: {len(generated_tokens)}")
print(f"Peak allocated GPU memory: {peak_memory:.2f} GiB")

print("\nModel inference completed.")
