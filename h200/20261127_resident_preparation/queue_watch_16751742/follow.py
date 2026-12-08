"""Read-only follower renewal; the tmux-owned observer alone queries Slurm."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
WINDOW='h200-campaign:h200-watch-16751742'

def main():
    assert sys.argv[1:] in ([],['--check-only'])
    raw=subprocess.check_output(['tmux','list-panes','-t',WINDOW,'-F','#{pane_pid}|#{pane_current_command}|#{pane_dead}'],text=True).strip().splitlines()
    assert len(raw)==1,'one existing observer pane required; inspect Slurm before any replacement'
    pid,command,dead=raw[0].split('|');assert command=='python3' and dead=='0'
    proc=Path('/proc')/pid;args=(proc/'cmdline').read_bytes().split(b'\0')
    assert str(ROOT/'watch.py').encode() in args,'observer command differs'
    assert (proc/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    log=ROOT/'results/watch.log';data=log.read_bytes();complete_lines=data.count(b'\n')
    complete=data.split(b'\n')[:complete_lines]
    print(json.dumps(dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='existing_tmux_observer_verified',observer_pid=int(pid),completed_log_lines=complete_lines,next_line=complete_lines+1,last_recorded_output=b'\n'.join(complete[-3:]).decode(errors='replace'),Slurm_queries=0,Git_writes=False,job_or_observer_restart=False)),flush=True)
    if sys.argv[1:]==['--check-only']:return
    # Count complete lines so a concurrently appended partial line is retained.
    os.execvp('tail',['tail','-n','+'+str(complete_lines+1),'-F',str(log)])
if __name__=='__main__':main()
