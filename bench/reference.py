"""Check model arithmetic with identical token histories before comparing free runs."""

import gc
import math

import torch
import torch.nn.functional as F

PROMPTS = ("请用中文简短介绍一下北京。", "The capital of France is", "请计算 23 + 19，并只给出结果。")


def difference(expected, actual, step):
    if not (expected.isfinite().all() and actual.isfinite().all()):
        raise FloatingPointError(f"non-finite logits at step {step}")
    hf, lt = expected.argmax().item(), actual.argmax().item()
    gap_hf = (expected[hf] - expected[lt]).item()
    gap_lt = (actual[lt] - actual[hf]).item()
    scale = max(abs(expected[hf].item()), abs(actual[lt].item()))
    bits = 8 if actual.dtype == torch.bfloat16 else 11
    ulp = 2 ** (math.frexp(scale)[1] - bits)
    x, y = expected.float(), actual.float()
    return {
        "step": step, "hf_token": hf, "lumentensor_token": lt,
        "max_abs": (x - y).abs().max().item(),
        "rmse": (x - y).square().mean().sqrt().item(),
        "cosine": F.cosine_similarity(x, y, dim=0).item(),
        "hf_candidate_gap": gap_hf, "lumentensor_candidate_gap": gap_lt,
        "rounding_compatible_candidate_gaps": max(gap_hf, gap_lt) <= 2 * ulp,
    }


def compare_prompt(engine, model, prompt, count):
    from lumentensor import SamplingParams

    tokenizer = engine.tokenizer
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_dict=False,
    )
    params = SamplingParams(max_tokens=count, ignore_eos=True, temperature=0)
    seq = engine.add_request(ids, params)
    past = None
    inputs = torch.tensor([ids], device=engine.device)
    history, steps = [], []

    # Only override the sampler result. Both engines consume the HF token on the next step.
    def force_token(module, args, output):
        steps.append(difference(expected, args[0][0], len(steps)))
        return chosen

    handle = engine.executor.runner.sampler.register_forward_hook(force_token)
    try:
        for _ in range(count):
            result = model(inputs, past_key_values=past, use_cache=True)
            past = result.past_key_values
            expected = result.logits[0, -1]
            chosen = expected.argmax().reshape(1)
            history.append(chosen.item())
            engine.step()
            if seq.last_token != history[-1] or seq.num_cached_tokens != (0 if seq.is_finished else len(seq) - 1):
                raise RuntimeError("teacher-forced token or KV state mismatch")
            inputs = chosen[None]
    finally:
        handle.remove()

    # No hook on the second pass. Measure divergence in unconstrained greedy generation.
    free = engine.add_request(ids, params)
    while not free.is_finished:
        engine.step()
    output = free.token_ids[free.num_prompt_tokens:]
    return {
        "prompt": prompt, "prompt_tokens": len(ids), "teacher_forced_steps": steps,
        "argmax_differences": sum(s["hf_token"] != s["lumentensor_token"] for s in steps),
        "hf_tokens": history, "lumentensor_free_tokens": output,
        "hf_text": tokenizer.decode(history, skip_special_tokens=True),
        "lumentensor_text": tokenizer.decode(output, skip_special_tokens=True),
    }


@torch.inference_mode()
def run(args, report):
    from transformers import AutoModelForCausalLM
    from lumentensor import LLM, Config

    report.data["method"] = "Same-history HF greedy teacher forcing, followed by a free greedy pass."
    for dtype in args.dtypes:
        context = max(1024, args.tokens + 128)
        cfg = Config(model_path=str(args.model), dtype=dtype, enforce_eager=True,
                     prefix_backend="none", context_len=context, max_num_seqs=4,
                     max_num_batched_tokens=512, num_kvcache_blocks=(context + 255) // 256 + 8)
        if cfg.context_len < context:
            raise ValueError("reduce --tokens to stay within the model context")
        engine = LLM(cfg)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, local_files_only=True, attn_implementation="eager", dtype=getattr(torch, dtype)
            ).to(engine.device).eval()
            for prompt in PROMPTS:
                row = compare_prompt(engine, model, prompt, args.tokens)
                report.save({"dtype": dtype, **row})
                print(f"{dtype}  {prompt}  argmax differences {row['argmax_differences']}/{args.tokens}")
            del model
        finally:
            engine.destroy()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
