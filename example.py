from lumentensor import LLM
from lumentensor import Config

from transformers import AutoTokenizer

config = Config(model_path="/home/apri1d0y/huggingface/Qwen/Qwen3-0.6B")
llm = LLM(config)

prompt = "who are you?"
tokenizer = AutoTokenizer.from_pretrained(config.model_path, local_files_only=True)

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False,
    add_generation_prompt=True,
)

for text in llm.generate(prompt, max_new_tokens=512, temperature=0.9, top_k=20, top_p=0.95):
    print(text, end="", flush=True)
