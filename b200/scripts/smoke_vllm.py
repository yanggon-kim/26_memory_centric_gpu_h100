"""P0 smoke: one stock vLLM generation. Correctness only, no timing."""
import json
from vllm import LLM, SamplingParams
if __name__ == "__main__":
    m = "Qwen/Qwen2.5-1.5B-Instruct"
    rev = json.load(open("b200/configs/model_revisions.json"))[m]
    llm = LLM(m, revision=rev, dtype="bfloat16", seed=20261013, max_model_len=8192, max_num_seqs=8,
              enable_prefix_caching=False, gpu_memory_utilization=0.5)
    out = llm.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=16, ignore_eos=True))
    print("SMOKE", json.dumps({"text": out[0].outputs[0].text, "ids": list(out[0].outputs[0].token_ids)}))
