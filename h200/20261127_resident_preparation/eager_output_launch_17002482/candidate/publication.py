"""Prospective bounded parent publisher; receipts stay outside input trees."""
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Publications:
    def __init__(self,repository,coordinator):
        self.repository=Path(repository).resolve()
        self.coordinator=Path(coordinator).resolve()
        self.records=[]

    def next_root(self):
        return self.coordinator.parent/(self.coordinator.name+'_publisher_'+str(len(self.records)+1).zfill(3))

    def publish(self,root,message):
        from h200_process_group import members,stop
        root=Path(root).resolve();receipt_root=self.next_root()
        assert root.is_relative_to(self.repository/'h200')
        assert not receipt_root.is_relative_to(root), 'publisher evidence must be outside checkpoint input'
        for folder in ('results','analysis','logs'):(receipt_root/folder).mkdir(parents=True,exist_ok=False)
        receipt=receipt_root/'results/publication.json';log=receipt_root/'logs/publication.log'
        (receipt_root/'analysis/report.md').write_text('# Bounded publication evidence\n\nCheckpoint input: '+str(root)+'. No new measurement.\n')
        command=[sys.executable,'-B',str(self.repository/'scripts/checkpoint_h200.py'),
            '--root',str(root),'--message',message,'--push']
        state=dict(status='starting',command=command,checkpoint_root=str(root),timeout_s=300,
            receipt_root=str(receipt_root),scientific_qualified=False)
        self.records.append(dict(root=str(receipt_root),receipt=str(receipt),checkpoint_root=str(root)))
        write(receipt,state)
        # Intent is durable before a publisher can start, including when the
        # owner itself is the checkpoint input. Never update it mid-checkpoint.
        write(self.coordinator/'results/publication_journal.json',dict(
            status='publisher_intents_checkpointed_receipts_require_independent_review',
            records=list(self.records),scientific_qualified=False,
            scope='Intent registry only; inspect each actual closed receipt after terminal accounting. A hard kill can leave an incomplete final receipt.'))
        process=None;handlers={}
        try:
            def interrupted(number,frame):raise SystemExit(128+number)
            for number in (signal.SIGINT,signal.SIGTERM):
                handlers[number]=signal.signal(number,interrupted)
            with log.open('x') as stream:
                try:
                    process=subprocess.Popen(command,cwd=self.repository,stdout=stream,
                        stderr=subprocess.STDOUT,start_new_session=True)
                    state['pid']=process.pid;write(receipt,state)
                    assert process.wait(timeout=300)==0, 'checkpoint failed'
                    assert not members(process.pid), 'publisher exited with live descendants'
                finally:
                    for number in handlers:signal.signal(number,signal.SIG_IGN)
                    if process is not None:state['cleanup']=stop(process,grace_s=5,kill_grace_s=5)
            lines=[line for line in log.read_text().splitlines() if line.strip()]
            result=json.loads(lines[-1])
            assert result['remote_verified'] is True and len(result['commit'])==40
            assert all(c in '0123456789abcdef' for c in result['commit'])
            state.update(status='remote_verified_after_closed_publisher',remote_commit=result['commit'])
            return state
        except BaseException as error:
            state.update(status='partial_or_failed',error=repr(error));raise
        finally:
            if process is not None:state['returncode']=process.returncode
            if log.exists():state['log_sha256']=sha(log)
            try:write(receipt,state)
            finally:
                for number,handler in handlers.items():signal.signal(number,handler)

    def assert_stopped(self):
        from h200_process_group import members
        for record in self.records:
            value=json.loads(Path(record['receipt']).read_text())
            assert value.get('cleanup',{}).get('cleanup_complete') is True
            assert not value['cleanup']['remaining_live_pids']
            assert not members(value['pid']), 'publisher still has live writers'
            root=Path(record['root']);assert sha(root/'logs/publication.log')==value['log_sha256']

    def snapshot_closed(self,bundle):
        import shutil
        self.assert_stopped()
        bundle=Path(bundle)
        for folder in ('results','analysis','raw'):(bundle/folder).mkdir(parents=True,exist_ok=False)
        copied=[]
        for index,record in enumerate(self.records,1):
            for relative in ('results/publication.json','logs/publication.log'):
                source=Path(record['root'])/relative
                digest=sha(source);target=bundle/'raw'/str(index)/relative
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
                assert sha(source)==sha(target)==digest
                copied.append(dict(original=str(source),copy=str(target.relative_to(bundle)),sha256=digest))
        write(bundle/'results/evidence.json',dict(status='closed_publisher_evidence_copied',records=list(self.records),
            files=copied,scientific_qualified=False,
            scope='Fixed snapshot before bundle construction. Later closeout publisher receipts remain separate and require terminal sealing.'))
        (bundle/'analysis/report.md').write_text('# Closed publisher evidence\n\nExact hashes of stopped publication logs and receipts; no new measurements. Later closeout receipts remain separate.\n')
        return bundle
