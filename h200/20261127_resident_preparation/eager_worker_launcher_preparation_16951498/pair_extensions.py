"""Prospective finite-pair profiling helpers; inline before frozen promotion."""


def eager_profile_command(command, session, root):
    command = list(map(str, command))
    assert command.count('--') == 1
    split = command.index('--')
    child = command[split+1:]
    scripts = Path(session['frozen_source_root'])/'scripts'
    assert child[:2] == [str(session['python']), str(scripts/'native_finite_actor.py')]
    assert '--gpu' in command[:split] and '--finite-completion' not in command[:split]
    child[1] = str(scripts/'h200_eager_native_capture.py')
    profile = [str(Path(session['cuda_home'])/'bin/nsys'), 'profile',
        '--sample=none', '--cpuctxsw=none', '--trace=cuda,nvtx', '--cuda-graph-trace=node',
        '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
        '--output='+str(Path(root)/'profiles/eager_worker')]
    return command[:split]+['--finite-completion','--']+profile+child


def export_eager_trace(root, session, cutoff):
    import sqlite3
    from h200_priority_campaign import write, sha
    from h200_process_group import members, stop
    assert cutoff-time.time()>210, 'complete CPU export/cleanup bound does not fit'
    root = Path(root)
    report = root/'profiles/eager_worker.nsys-rep'
    database = root/'profiles/eager_worker.sqlite'
    assert report.is_file() and report.stat().st_size>0 and not database.exists()
    log = root/'logs/eager_worker_export.log'
    receipt = root/'results/eager_worker_export.json'
    assert not receipt.exists()
    report_sha = sha(report)
    command = [str(Path(session['cuda_home'])/'bin/nsys'),'export','--type=sqlite',
        '--output='+str(database),str(report)]
    state = dict(status='starting',command=command,timeout_s=180,
        report=str(report),report_sha256=report_sha,actual_kernel_placement_qualified=False,
        clean_timing_qualified=False,serving_qualified=False)
    write(receipt,state)
    process = None
    try:
        with log.open('x') as stream:
            try:
                process = subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                state['pid'] = process.pid
                write(receipt,state)
                assert process.wait(timeout=180)==0, 'Nsight CPU export failed'
                assert not members(process.pid), 'export launcher exited with live descendants'
            finally:
                if process is not None:
                    state['cleanup'] = stop(process,grace_s=5,kill_grace_s=5)
        assert sha(report)==report_sha, 'closed Nsight report changed during export'
        assert database.is_file() and database.stat().st_size>0
        connection = sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)
        try:
            counts = {table:connection.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
                for table in ('CUPTI_ACTIVITY_KIND_KERNEL','NVTX_EVENTS')}
        finally:
            connection.close()
        assert all(value>0 for value in counts.values()), 'empty CUDA/NVTX capture'
        state.update(status='nonempty_export_external_kernel_review_pending',
            database=str(database),database_sha256=sha(database),table_counts=counts)
        return state
    except BaseException as error:
        state.update(status='partial_or_failed',error=repr(error))
        raise
    finally:
        if log.exists():state['log_sha256']=sha(log)
        if process is not None:state['returncode']=process.returncode
        write(receipt,state)
