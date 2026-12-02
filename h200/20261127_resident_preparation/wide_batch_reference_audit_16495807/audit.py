"""Read-only retained failure and installed sampler capability audit; no GPU."""
from pathlib import Path
import datetime as dt
import hashlib
import json

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
SITE=Path('/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/lib/python3.10/site-packages')

def main():
    inputs={}
    def read(path):
        value=path.read_bytes();inputs[str(path)]=hashlib.sha256(value).hexdigest();return value.decode()
    refinement=REPO/'h200/20261127_resident_preparation/results/B32_reference_component_refinement_16330883.json'
    old=json.loads(read(refinement))
    assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest()==value for name,value in old['input_sha256'].items())
    inputs.update(old['input_sha256'])
    hf=old['rows'][1];assert hf['artifact']=='B32_deterministic_HF_reference.json'
    assert hf['dynamic_outputs_internally_identical'] and hf['static_outputs_internally_identical'] and hf['all_six_static_match_dynamic_reference']
    assert not hf['all_static_match_vLLM_source'] and hf['source_difference_count_trial0']==916
    sampler=read(SITE/'vllm/v1/sample/sampler.py');generation=read(SITE/'transformers/generation/utils.py')
    model=read(SITE/'vllm/config/model.py');args=read(SITE/'vllm/engine/arg_utils.py');sampling=read(SITE/'vllm/sampling_params.py')
    controlled=read(REPO/'scripts/controlled_vllm_experiments.py')
    assert 'return logits.argmax(dim=-1).view(-1)' in sampler
    assert 'next_tokens = torch.argmax(next_token_scores, dim=-1)' in generation
    assert 'elif logprobs_mode == "raw_logits":' in sampler and 'logprobs_mode: LogprobsMode' in model
    assert 'logprobs_mode=self.logprobs_mode' in args and 'logprob_token_ids: list[int] | None = None' in sampling
    assert "logprobs=config.get('diagnostic_logprobs')" in controlled and "'diagnostic_logprobs'" in controlled
    allowed=controlled.split('    allowed=',1)[1].split("    assert set(config.get('engine',{}))",1)[0]
    assert 'logprobs_mode' not in allowed and 'logprob_token_ids' not in controlled
    result=dict(classification='CPU_source_capability_and_retained_evidence_audit',observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        retained_failure=dict(job_id='16330883',deterministic_dynamic_static_internally_agree=True,
            matches_vLLM=False,differing_IDs_first_trial=916,first_difference=hf['first_difference_score_diagnostic']['first_difference'],
            separate_HF_top2_margin=hf['first_difference_score_diagnostic']['top2_margin'],vLLM_raw_logits_available=False),
        source_findings=dict(vLLM_greedy='Tensor.argmax(dim=-1)',HF_greedy='torch.argmax(next_token_scores, dim=-1)',
            same_PyTorch_primitive_at_source_level=True,identical_runtime_or_numeric_logits_proved=False,
            installed_vLLM_raw_logits_mode_present=True,installed_selected_token_score_API_present=True,
            current_campaign_runner_exposes_raw_logits=False),
        next_diagnostic='After current queued comparison closes: version a bounded diagnostic adapter using raw_logits mode and fixed selected-token IDs on the original full inputs. Record complete outputs; check instrumentation perturbation and prefix alignment; preserve all failed gates. No prompt/output selection or oracle weakening.',
        limits='Installed source capability only, not a GPU-path test or proof of the original mismatch cause. No sampler repair or timing qualification is justified by HF ties alone.',
        new_GPU_execution=False,queued_source_changed=False,scientific_coverage_increment=0,input_sha256=inputs)
    assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest()==value for name,value in inputs.items())
    (HERE/'results').mkdir(exist_ok=True);(HERE/'analysis').mkdir(exist_ok=True)
    (HERE/'results/audit.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'analysis/report.md').write_text('''# Wide-batch reference failure: source audit and next diagnostic

This read-only audit preserves the B8/B32 blocks. It adds no GPU execution, timing result or qualified coverage and changes no queued numerical or launcher source.

The retained B32 refinement already establishes that deterministic HF DynamicCache and unchanged StaticCache outputs agree internally, while differing from vLLM in916 IDs in the first trial. The separately scored HF first disagreement is request6/token36 (8903 versus101129), with an exact BF16 tie in that HF call. No corresponding vLLM raw logits were captured, so this does not establish the causal mechanism.

In the installed pinned stack, vLLM's greedy path calls Tensor.argmax and HF's path calls torch.argmax. These use the same PyTorch primitive at source level; source inspection does not prove identical compiled/runtime behavior or identical input logits. A different sampler tie-breaking rule is not established, and replacing argmax without aligned scores is unsupported.

The installed vLLM source exposes raw_logits logprobs mode through EngineArgs/ModelConfig and selected-token score requests through SamplingParams.logprob_token_ids. The campaign runner currently exposes top-token diagnostic logprobs but its engine whitelist and sampling setup do not expose those raw/selected-token options. This is an adapter gap, not evidence that the library lacks the capability. Installed-source inspection is not an allocated-GPU capability test.

Resume only after the active queued comparison closes: version a bounded adapter on the original full inputs, retain all output IDs and score semantics, compare instrumented versus uninstrumented outputs, and require aligned prefixes before attributing a score difference. Use actual owned UUID/source/runtime gates and label all diagnostic times separately. Do not pick favorable prompts, tokens or trials, alter BF16/model precision, substitute references, or promote any failed strict gate. The ordinary B8/B32 curves remain blocked until their own full qualification succeeds. Reproduce this source audit with `audit.py`; all input hashes are in results/audit.json.
''')
    print(json.dumps({k:result[k] for k in ('classification','source_findings','new_GPU_execution','queued_source_changed','scientific_coverage_increment')}))

if __name__=='__main__':main()
