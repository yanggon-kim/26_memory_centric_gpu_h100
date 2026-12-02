"""Pilot-derived launch admission, not a model timing estimator."""
import math


def case_bound(elapsed_s,data,target_trials=10):
    case=data['cases'][0];trials=case['trials']
    assert len(trials)==3 and len(case['warmup_output_ids'])==3
    assert target_trials==10 and case['generated_tokens']==64
    assert math.isfinite(elapsed_s) and elapsed_s>0
    starts=[t['wall_start_unix_ns'] for t in trials]
    cycles=[(b-a)/1e9 for a,b in zip(starts,starts[1:])]
    assert all(math.isfinite(x) and x>0 for x in cycles)
    # Measured-to-measured start gaps include request setup, prefill,
    # conditioning, decode, output checks and publication between requests.
    # Keep the entire observed startup/warmup/cleanup cost once, then add
    # seven more conservative request cycles. Do not multiply startup by13/6.
    cycle=max(cycles+[t['wall_ms']/1000 for t in trials])
    extra_cycle_s=cycle*1.5+2
    bound=elapsed_s+(target_trials-len(trials))*extra_cycle_s+60
    return dict(estimated_process_s=bound,observed_pilot_s=elapsed_s,
        observed_intertrial_cycles_s=cycles,extra_cycle_bound_s=extra_cycle_s,
        target_trials=target_trials,all_original_pilot_cost_retained=True,
        basis='Pilot process once plus7extra observed-cycle1.5x+2s and60s margin; analytical scheduling bound only, no deadline/preemption guarantee.')
