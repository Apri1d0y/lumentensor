from lumentensor import LLM, Config, SamplingParams
from transformers import AutoTokenizer

import os

os.environ["PATH"] = "/home/apri1d0y/AIInfra/nano-vllm/.venv/bin:" + os.environ["PATH"]

config = Config(model_path="/home/apri1d0y/huggingface/Qwen/Qwen3-0.6B")
tokenizer = AutoTokenizer.from_pretrained(config.model_path)

llm = LLM(config)

sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = [
    "introduce yourself",
    "list all prime numbers within 100",
    "introduce yourself briefly"
]
prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for prompt in prompts
]

outputs = llm.generate_batch(prompts, sampling_params)

for prompt, output in zip(prompts, outputs):
    print("\n")
    print(f"Prompt: {prompt!r}")
    print(f"Completion: {output!r}")
