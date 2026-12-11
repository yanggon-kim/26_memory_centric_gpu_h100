"""Prospective eager functional arm scope, reference reuse and publication."""


def eager_arm(args):
    arm = getattr(args, 'eager_control_arm', None)
    reuse = getattr(args, 'reuse_eager_reference_root', None)
    if arm is None:
        assert reuse is None
        return None
    assert arm in ('stock', 'green132', 'green112')
    assert list(args.contexts) == [4096, 4096] and args.generated_tokens == 64
    return dict(arm=arm, requested_consumer_sm_count={'stock':None,'green132':132,'green112':112}[arm],
        scope='Intrusive all-eager B1/C4096 two-distinct-document/full64 real-KV functional control; stock full producer and one-seat consumer. No optimized, clean timing, loaded capacity, goodput or energy admission.')


def eager_workload_paths(script):
    import hashlib
    root = Path(script).resolve().parents[1]
    paths = [root/'configs/workloads'/('h200_eager_document'+str(i)+'.json') for i in (0,1)]
    expected = ['d4d233fd6dcc5f35391b1efb0d23e350bf13596dff43ee45f66dfb374a2da56f',
                '17a84c9fe56b0d702e33e23584f81ef655dc898fae374c0104ec7e6aaea2d139']
    assert all(hashlib.sha256(path.read_bytes()).hexdigest()==digest for path,digest in zip(paths,expected))
    return paths


def reuse_eager_references(root, sessions, configs):
    from h200_priority_campaign import load, sha, valid_tokens, strict_reference_record
    assert set(sessions)=={'producer','consumer'}
    root = Path(root).resolve()
    disposition = load(root/'reference_disposition.json')
    assert disposition['status']=='passed' and not disposition['errors']
    roles = ('producer','consumer')
    assert set(disposition['outcomes'])==set(roles)
    preflight = load(root/'eager_workload_preflight.json')
    assert preflight['status']=='CPU_tokenized_distinct_complete_inputs'
    assert preflight['GPU_execution'] is False and preflight['CUDA_initialized'] is False
    assert preflight['config_sha256']==sha(root/'eager_preflight_configs.json')
    assert load(root/'eager_preflight_configs.json')==configs
    assert len(preflight['rows'])==2
    results, prompts = [], []
    for role, config in zip(roles, configs):
        certificate = disposition['outcomes'][role]
        assert set(certificate)=={'reference_run','reference_run_sha256','HF_reference','HF_reference_sha256','reference_session','reference_session_sha256'}
        for name in ('reference_run','HF_reference','reference_session'):
            path = Path(certificate[name]).resolve()
            assert path.is_relative_to(root/role), 'reference escaped declared role root'
            assert sha(path)==certificate[name+'_sha256']
        reference = load(certificate['reference_run'])
        old = load(certificate['reference_session'])
        current = sessions[role]
        for key in ('slurm_job_id','expected_hostname','gpu_uuid','frozen_source_identity','python'):
            assert old[key]==current[key], 'reference belongs to a different allocation/runtime/source'
        assert reference['config']==config, 'reference inputs/settings differ'
        assert valid_tokens(reference)
        assert strict_reference_record(load(certificate['HF_reference']),certificate['reference_run_sha256'])
        case = reference['cases'][0]
        assert case['batch_size']==1 and case['context_length']==4096 and case['generated_tokens']==64
        expected = preflight['rows'][roles.index(role)]
        assert case['prompt_ids']==expected['prompt_ids'] and case['prompt_sha256']==expected['prompt_sha256']
        assert reference['workload']['file_sha256']==expected['workload_sha256']==config['eager_worker_input']['workload_sha256']
        assert reference['engine_settings']['enforce_eager'] is True
        assert reference['engine_settings']['max_num_seqs']==1
        prompts.append(case['prompt_ids'])
        results.append(dict(certificate))
    assert prompts[0]!=prompts[1]
    return results


def apply_eager_arm(pair, plan):
    pair = dict(pair)
    pair.update(eager_worker_profile='native_eager_client_and_drain_capture_v1',
        finite_completion_protocol='native_eager_finite_v1')
    if plan['requested_consumer_sm_count'] is not None:
        pair['eager_decoder_allocation']=dict(protocol='native_eager_B1C4096_green_v1',
            requested_sm_count=plan['requested_consumer_sm_count'])
    return pair


def publish_eager_boundary(root, repository, cutoff):
    """Keep publication logs/receipts outside the checkpoint's input tree."""
    import sys
    from h200_priority_campaign import write, sha
    from h200_process_group import members, stop
    assert cutoff-time.time()>330, 'complete publication/cleanup bound does not fit'
    root, repository = Path(root).resolve(), Path(repository).resolve()
    folder = root.parent/(root.name+'_publication_receipts')
    folder.mkdir(exist_ok=False)
    receipt, log = folder/'publication.json', folder/'publication.log'
    command = [sys.executable,'-B',str(repository/'scripts/checkpoint_h200.py'),
        '--root',str(root),'--message','Publish bounded eager decode-worker functional control','--push']
    state = dict(status='starting',command=command,timeout_s=300,checkpoint_root=str(root))
    write(receipt,state)
    process = None
    try:
        with log.open('x') as stream:
            try:
                process=subprocess.Popen(command,cwd=repository,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                state['pid']=process.pid;write(receipt,state)
                assert process.wait(timeout=300)==0, 'checkpoint publication failed'
                assert not members(process.pid), 'publisher exited with live descendants'
            finally:
                if process is not None:state['cleanup']=stop(process,grace_s=5,kill_grace_s=5)
        lines=[line for line in log.read_text().splitlines() if line.strip()]
        result=json.loads(lines[-1])
        assert result['remote_verified'] is True and len(result['commit'])==40
        state.update(status='remote_verified_after_closed_publisher',remote_commit=result['commit'])
        return state
    except BaseException as error:
        state.update(status='partial_or_failed',error=repr(error))
        raise
    finally:
        if log.exists():state['log_sha256']=sha(log)
        if process is not None:state['returncode']=process.returncode
        write(receipt,state)
