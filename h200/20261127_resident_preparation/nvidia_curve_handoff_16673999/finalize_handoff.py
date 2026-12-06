"""Finalize an observer presentation unit; no GPU work or Git writes."""
import datetime
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    data=json.loads((HERE/'results/curves.json').read_text());inputs=dict(data['input_sha256']);figures=[]
    for name in ('plot','plot_v2'):
        receipt=HERE/'results'/(name+'.json');record=json.loads(receipt.read_text())
        assert record['status']=='retained_curves_plotted' and record['GPU_execution'] is False and record['new_measurements'] is False
        assert sha(HERE/'results/curves.json')==record['input_sha256'] and sha(HERE/(name+'.py'))==record['script_sha256']
        for output in record['outputs']:
            path=Path(output['path']);assert path.is_relative_to(HERE)
            assert path.stat().st_size==output['bytes'] and sha(path)==output['sha256'];figures.append(output)
        inputs[str(receipt.relative_to(REPO))]=sha(receipt)
    controls=json.loads((HERE/'results/full_controls.json').read_text())
    assert controls['status']=='retained_full_eager_controls_presented' and sha(HERE/'full_controls.py')==controls['script_sha256']
    inputs.update(controls['input_sha256'])
    for name,expected in inputs.items():assert sha(REPO/name)==expected,'pinned retained input changed: '+name
    report=HERE/'analysis/report.md';text=report.read_text();assert '![Retained H200' not in text
    anchor='## Context4096';assert anchor in text
    figure='![Retained H200 eager SM sweeps](../results/retained_eager_sm_curves_v2.png)\n\n[Download PDF](../results/retained_eager_sm_curves_v2.pdf). Rendering: `plot_v2.py`; data and commands: results/plot_v2.json. The original rendering is preserved. Both figures use the same pinned numerical inputs; version2 changes legend placement only.\n\n'
    report.write_text(text.replace(anchor,figure+anchor,1))
    record=dict(status='presentation_ready_pending_safe_publication',reviewed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),GPU_execution=False,new_scientific_qualification=False,full_raw_gate_reaudit=False,input_sha256=inputs,figures=figures,report_sha256=sha(report),commands=['summarize.py','full_controls.py','plot.py','plot_v2.py','finalize_handoff.py'],script_sha256={name:sha(HERE/name) for name in ('summarize.py','full_controls.py','plot.py','plot_v2.py','finalize_handoff.py')},visual_review='Version2 inspected: legend clear of data, both contexts and95%intervals visible, actual SM ticks and units retained, eager/conditioning/source separation and optimized-path limitation explicit.',scope='Hash-checked retained qualified curve presentation, original full controls and independent NVIDIA threshold reproduction only. No GPU acquisition, raw-gate requalification, architecture, goodput, bandwidth or energy promotion.')
    with (HERE/'results/handoff_review.json').open('x') as stream:json.dump(record,stream,indent=2);stream.write('\n')
    base=HERE.parent;path=base/'results/campaign_progress.json';manifest=json.loads(path.read_text());assert manifest['current_job_id']=='16673999'
    manifest['retained_NVIDIA_curve_handoff'].update(figure=str((HERE/'results/retained_eager_sm_curves_v2.png').relative_to(REPO)),pdf=str((HERE/'results/retained_eager_sm_curves_v2.pdf').relative_to(REPO)),review=str((HERE/'results/handoff_review.json').relative_to(REPO)),status=record['status'])
    manifest['updated_utc']=record['reviewed_utc'];temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(manifest,indent=2)+'\n');temporary.replace(path)
    print(json.dumps(dict(status=record['status'],figures_verified=len(figures),pinned_inputs_verified=len(inputs),GPU_execution=False)))
if __name__=='__main__':main()
