"""Present stored unrestricted and full restricted controls without new estimates."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    data=json.loads((HERE/'results/curves.json').read_text());rows=[];inputs={}
    for cohort in data['cohorts']:
        review_path=REPO/cohort['review'];assert sha(review_path)==cohort['review_sha256'];review=json.loads(review_path.read_text())
        path=Path(review['curve']);path=path if path.is_absolute() else REPO/path
        assert sha(path)==review['curve_sha256'];curve=json.loads(path.read_text());inputs[str(path.relative_to(REPO))]=sha(path)
        stock=curve['unrestricted_stock'];full=next(p for p in curve['points'] if p['actual_sm_count']==132)
        assert stock['qualified'] and full['qualified'] and stock['actual_sm_count']==132
        assert curve['complete_qualified_curve'] and curve['drift_references']['complete']
        assert curve['drift_references']['required_acquisitions']==[0,1,2] and len(curve['drift_references']['sources'])==6
        primary={};both={}
        for tolerance in (.05,.1,.25):
            primary[str(tolerance)]=min(p['actual_sm_count'] for p in curve['points'] if p['ratio']['ci95'][1]<=1+tolerance)
            both[str(tolerance)]=min(p['actual_sm_count'] for p in curve['points'] if max(p[k]['ci95'][1] for k in ('ratio','ratio_to_full_green'))<=1+tolerance)
            assert primary[str(tolerance)]==both[str(tolerance)]==cohort['thresholds'][str(tolerance)]
        rows.append(dict(context=cohort['context'],gpu_uuid=cohort['gpu_uuid'],numerical_identity=cohort['numerical_identity'],unrestricted_stock=stock,full_restricted_control=full,drift_references=curve['drift_references'],primary_stock_thresholds=primary,both_controls_cross_check=both))
    for name,value in inputs.items():assert sha(REPO/name)==value
    record=dict(status='retained_full_eager_controls_presented',GPU_execution=False,new_measurements=False,input_sha256=inputs,rows=rows,script_sha256=sha(Path(__file__)),scope='Stored same-cohort eager controls and bootstrap intervals. Primary thresholds use unrestricted stock; a stricter both-control cross-check yields the same tested counts. No new sampling, pooled context estimate or optimized result.')
    with (HERE/'results/full_controls.json').open('x') as stream:json.dump(record,stream,indent=2);stream.write('\n')
    report=HERE/'analysis/report.md';text=report.read_text();assert '## Full eager controls' not in text
    old='Thresholds require the retained upper95% paired latency-ratio bounds to satisfy the tolerance against both stock full and full restricted-path controls.'
    new='The stored primary thresholds use the unrestricted-stock reference. As a conservative cross-check, the same smallest tested counts also satisfy the retained upper95% bounds against the full restricted-path control.'
    assert old in text;text=text.replace(old,new)
    text+='\n## Full eager controls\n\nThese are the stored unrestricted stock and full restricted-path controls from each original cohort, with their existing95% bootstrap intervals. Six interleaved/end full-path drift references are retained per context. Source/interval metadata and the threshold cross-check are in results/full_controls.json; command: measurement-python -B full_controls.py.\n\n| Context | Control | Actual SMs | ms/decode tick |95% CI|\n|---:|---|---:|---:|---:|\n'
    for row in rows:
        for label,key in (('Unrestricted stock','unrestricted_stock'),('Full restricted path','full_restricted_control')):
            p=row[key];lo,hi=p['latency_ms']['ci95'];text+=f"|{row['context']}|{label}|{p['actual_sm_count']}|{p['latency_ms']['value']:.4f}|{lo:.4f}–{hi:.4f}|\n"
    text+='\nAt4K, the80SM upper95% regression is5.277% against stock and4.995% against the full restricted path. The stock criterion therefore does not demonstrate the5% tolerance at80SM; the smallest demonstrated tested count is112. Retained nonmonotonic points and the separate device/source cohorts remain explicit.\n'
    report.write_text(text)
    print(json.dumps(dict(status=record['status'],contexts=[r['context'] for r in rows],GPU_execution=False)))
if __name__=='__main__':main()
