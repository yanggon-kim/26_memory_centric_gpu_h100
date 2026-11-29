"""Read-only exact finite-trace accounting; no clean/steady-state qualification."""
from h200_serving_trace import make_trace,trial_seed,summarize
from h200_review_serving_pilot import check_requests,check_schedule


def verify_trace(manifest,row,data,expected,sources):
    pilot=manifest['pilot']
    assert type(pilot) is bool
    acquisition=manifest['acquisition'];assert acquisition in range(3)
    phase=row['phase']
    assert phase in ('warmup','functional' if pilot else 'judging')
    assert row['trial'] in range(3 if phase=='warmup' or pilot else 10)
    split='development' if phase=='functional' else phase
    seed=trial_seed(acquisition,row['trial'],split)
    trace=make_trace(seed,manifest['rate'],manifest['request_count'],phase)
    assert trace==data['trace'] and row['trace_sha256']==trace['sha256']
    assert row['trace_seed']==seed
    assert row['status']==data['status']=='finite_trace_exact_outputs_and_composition_passed'
    assert data['policy_identity']['policy']==row['policy']
    assert data['clean_serving_qualified'] is False and data['primary_J_per_token'] is None
    assert data['slo']==manifest['slo']
    check_requests(data['requests'],expected,trace['offered_s'])
    schedule=check_schedule(data,manifest['context'],row['policy'],sources)
    summary=summarize(data['requests'],data['summary']['observation_wall_s'],manifest['slo'])
    assert data['summary']==summary
    assert summary['all_requests_completed'] and not summary['steady_state_demonstrated']
    steps={name:[s['gpu_event_ms'] for s in data['steps'] if s['composition']==name]
           for name in ('decode_only','prefill_only','mixed','empty')}
    return dict(phase=phase,trial=row['trial'],policy=row['policy'],trace_sha256=trace['sha256'],
        request_accounting=summary,schedule=schedule,instrumented_engine_step_event_ms=steps,
        decoder_step_latency_is_request_ITL=False,clean_timing_qualified=False,
        steady_state_qualified=False,primary_J_per_token=None,
        scope='Instrumented finite trace including drain; offered denominator and per-request timestamps retained. Event-marked engine steps are separate from request token gaps and goodput. Source/UUID/strictHF/process/isolation/clock gates remain separate. No tuned deployment frontier or steady-state capacity claim.')
