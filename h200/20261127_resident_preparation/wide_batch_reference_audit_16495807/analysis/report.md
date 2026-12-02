# Wide-batch reference failure: source audit and next diagnostic

This read-only audit preserves the B8/B32 blocks. It adds no GPU execution, timing result or qualified coverage and changes no queued numerical or launcher source.

The retained B32 refinement already establishes that deterministic HF DynamicCache and unchanged StaticCache outputs agree internally, while differing from vLLM in916 IDs in the first trial. The separately scored HF first disagreement is request6/token36 (8903 versus101129), with an exact BF16 tie in that HF call. No corresponding vLLM raw logits were captured, so this does not establish the causal mechanism.

In the installed pinned stack, vLLM's greedy path calls Tensor.argmax and HF's path calls torch.argmax. These use the same PyTorch primitive at source level; source inspection does not prove identical compiled/runtime behavior or identical input logits. A different sampler tie-breaking rule is not established, and replacing argmax without aligned scores is unsupported.

The installed vLLM source exposes raw_logits logprobs mode through EngineArgs/ModelConfig and selected-token score requests through SamplingParams.logprob_token_ids. The campaign runner currently exposes top-token diagnostic logprobs but its engine whitelist and sampling setup do not expose those raw/selected-token options. This is an adapter gap, not evidence that the library lacks the capability. Installed-source inspection is not an allocated-GPU capability test.

Resume only after the active queued comparison closes: version a bounded adapter on the original full inputs, retain all output IDs and score semantics, compare instrumented versus uninstrumented outputs, and require aligned prefixes before attributing a score difference. Use actual owned UUID/source/runtime gates and label all diagnostic times separately. Do not pick favorable prompts, tokens or trials, alter BF16/model precision, substitute references, or promote any failed strict gate. The ordinary B8/B32 curves remain blocked until their own full qualification succeeds. Reproduce this source audit with `audit.py`; all input hashes are in results/audit.json.
