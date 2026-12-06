"""Plot retained qualified curves with their stored intervals, using no GPU."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
HERE=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']='/tmp/h200-retained-curves-kx32b0y0'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    source=HERE/'results/curves.json';identity=sha(source)
    data=json.loads(source.read_text())
    assert data['status']=='retained_qualified_curves_presented' and data['GPU_execution'] is False
    assert [c['context'] for c in data['cohorts']]==[4096,16384]
    outputs=[HERE/'results'/('retained_eager_sm_curves_v2.'+suffix) for suffix in ('png','pdf')]
    assert not any(p.exists() for p in outputs), 'exclusive output: inspect existing artifacts before rerun'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10.5,5.1),sharey=True)
    for ax,cohort,color in zip(axes,data['cohorts'],('#175d8d','#ae4a18')):
        points=sorted(cohort['points'],key=lambda p:p['actual_sm_count'])
        assert all(p['qualified'] for p in points)
        x=[p['actual_sm_count'] for p in points];y=[p['latency_ms']['value'] for p in points]
        lower=[p['latency_ms']['value']-p['latency_ms']['ci95'][0] for p in points]
        upper=[p['latency_ms']['ci95'][1]-p['latency_ms']['value'] for p in points]
        assert all(v>=0 for v in lower+upper)
        ax.errorbar(x,y,yerr=[lower,upper],marker='o',markersize=5,color=color,linewidth=1.5,capsize=3,label='Median and 95% interval')
        ax.axhline(y[-1],color='#666666',linestyle=':',linewidth=1,label='132-SM restricted control')
        ax.set_title(f"Context {cohort['context']:,}",fontweight='bold')
        ax.set_xlabel('Actual decoder SMs');ax.set_xticks(x);ax.set_xlim(35,137);ax.set_ylim(20,27)
        ax.grid(axis='y',alpha=.22)
        thresholds=cohort['thresholds']
        ax.text(.04,.96,'Smallest tested SMs within 5% / 10% / 25%:\n'+f"{thresholds['0.05']} / {thresholds['0.1']} / {thresholds['0.25']}",transform=ax.transAxes,va='top',fontsize=9)
        ax.text(.04,.04,'GPU '+cohort['gpu_uuid'][4:12]+'; source '+cohort['numerical_identity'][:8],transform=ax.transAxes,fontsize=8,color='#444444')
    axes[0].set_ylabel('Decode latency (ms/tick)')
    axes[1].legend(loc='center right',bbox_to_anchor=(1,.72),fontsize=8,frameon=False)
    fig.suptitle('H200 Qwen2.5-32B BF16 — retained eager SM sweeps',fontsize=14,fontweight='bold',y=.97)
    fig.text(.5,.055,'Batch 1; memory_settle_v3; 3 independent acquisitions × 10 timed trials/condition. Separate GPU/source cohorts.\nStored acquisition/trial bootstrap intervals. Lines guide the eye; thresholds apply only to tested counts.\nOptimized SM restriction remains blocked. Decode latency is separate from serving goodput.',ha='center',va='center',fontsize=8)
    fig.subplots_adjust(left=.08,right=.98,bottom=.23,top=.84,wspace=.12)
    for path in outputs:fig.savefig(path,dpi=200,bbox_inches='tight')
    plt.close(fig)
    assert sha(source)==identity
    record=dict(status='retained_curves_plotted',GPU_execution=False,new_measurements=False,input=str(source),input_sha256=identity,script_sha256=sha(Path(__file__)),matplotlib_version=matplotlib.__version__,outputs=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in outputs],scope='Visual presentation of stored qualified eager curves and uncertainty only; no resampling, interpolation, cross-cohort ratio or new qualification.')
    with (HERE/'results/plot_v2.json').open('x') as stream:json.dump(record,stream,indent=2);stream.write('\n')
    print(json.dumps(record))
if __name__=='__main__':main()
