"""CPU diagnostic figure; original isolation failure remains binding."""
import hashlib
import json
from pathlib import Path
import sys

PREP=Path(__file__).resolve().parent
sys.path.insert(0,str(PREP.parents[1]/'scripts'))
from h200_connector_timeline import read


def union(intervals):
    merged=[]
    for start,end in sorted(intervals):
        if end<=start:continue
        if merged and start<=merged[-1][1]:merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:merged.append((start,end))
    return merged


def intersection(a,b):
    a=union(a);b=union(b);i=j=0;total=0
    while i<len(a) and j<len(b):
        total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return total


def main(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root).resolve();assert root.is_relative_to(PREP)
    data=json.loads((root/'recovery.json').read_text())
    assert data['status']=='rejected_isolation_CPU_diagnostics_recovered' and not data['isolation_qualified']
    targets=[root/(name+suffix) for name in ('diagnostic_timeline_v2',) for suffix in ('.png','.pdf','.json')]
    assert all(not p.exists() for p in targets)
    timelines={}
    for row in data['rows']:
        assert hashlib.sha256(Path(row['database']).read_bytes()).hexdigest()==row['database_sha256']
        assert row['conditional_clock_bounds']['constant_offset_feasible']
        timelines[row['role']]=read(row['database'],row['actor_pid'],row['timeline']['selected_range']['resolved_text'])
    by_role={r['role']:r for r in data['rows']}
    origin=min(by_role[role]['conditional_clock_bounds']['intersection_lower_ns']+
        timelines[role]['selected_range']['start'] for role in by_role)
    groups=[]
    for role in ('producer','consumer'):
        methods=(None,'P2pNcclConnector.save_kv_layer','P2pNcclEngine.send') if role=='producer' else (
            'P2pNcclEngine.recv','P2pNcclConnector.start_load_kv',None)
        for method in methods:
            kernels=[k for k in timelines[role]['selected_kernels']
                if (k['innermost_connector_NVTX'].split('/')[1] if k['innermost_connector_NVTX'] else None)==method]
            if not kernels:continue
            lower,upper=by_role[role]['conditional_clock_bounds']['conditional_offset_interval_ns']
            possible=union([(k['start']+lower,k['end']+upper) for k in kernels])
            guaranteed=union([(k['start']+upper,k['end']+lower) for k in kernels])
            groups.append({'role':role,'method':method,'kernel_records':len(kernels),
                'possible_intervals':possible,'guaranteed_intervals':guaranteed})
    producer=union([p for g in groups if g['role']=='producer' for p in g['possible_intervals']])
    producer_core=union([p for g in groups if g['role']=='producer' for p in g['guaranteed_intervals']])
    receiver=next(g for g in groups if g['method']=='P2pNcclEngine.recv')
    overlap=[intersection(producer_core,receiver['guaranteed_intervals']),
        intersection(producer,receiver['possible_intervals'])]
    colors={None:'#8e9aa8','P2pNcclConnector.save_kv_layer':'#bd5b95',
        'P2pNcclEngine.send':'#247d8f','P2pNcclEngine.recv':'#cb8b22','P2pNcclConnector.start_load_kv':'#56875a'}
    labels={None:'unmatched GPU activity','P2pNcclConnector.save_kv_layer':'save scope (RID unassigned)',
        'P2pNcclEngine.send':'send scope (RID explicit)','P2pNcclEngine.recv':'recv scope (RID unassigned)',
        'P2pNcclConnector.start_load_kv':'load scope (RID unassigned)'}
    fig,ax=plt.subplots(figsize=(13,5.5))
    for i,g in enumerate(groups):
        pairs=[((a-origin)/1e6,(b-a)/1e6) for a,b in g['possible_intervals']]
        ax.broken_barh(pairs,(i-.30,.6),facecolors=colors[g['method']],linewidths=0,rasterized=True)
    ax.set_yticks(range(len(groups)),[g['role'].capitalize()+': '+labels[g['method']] for g in groups])
    ax.invert_yaxis();ax.set_xlim(left=0);ax.set_xlabel('Conditional common-host monotonic time from earliest selected NVTX range (ms)')
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('DIAGNOSTIC ONLY — consumer isolation rejected',color='#a51c30',fontsize=15,weight='bold',y=.98)
    ax.set_title('Qwen2.5-32B BF16 · context 16K · one profiled metadata request · activity envelopes',fontsize=10,pad=12)
    widths=[by_role[r]['conditional_clock_bounds']['conditional_interval_width_ns']/1000 for r in ('producer','consumer')]
    foot=('Constant-offset/equal-rate clock assumption; offset widths: producer %.3f µs, consumer %.3f µs.\n'
        'Bars show possible activity envelopes, not exact cross-role alignment or semantic layer compute.\n'
        'One instrumented request; no clean producer ratio, wire time, physical bandwidth, goodput or energy claim.')%tuple(widths)
    fig.text(.02,.015,foot,fontsize=8,color='#444444')
    fig.subplots_adjust(left=.32,right=.985,bottom=.20,top=.84)
    fig.savefig(targets[0],dpi=160);fig.savefig(targets[1]);plt.close(fig)
    receipt={'classification':'Diagnostic-only conditional timeline; original consumer isolation rejected',
        'source_recovery_sha256':hashlib.sha256((root/'recovery.json').read_bytes()).hexdigest(),
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'conditional_overlap_producer_any_and_consumer_recv_ns':overlap,
        'overlap_scope':'Lower bound intersects guaranteed per-kernel cores; upper bound intersects possible envelopes. Conditional on both feasible constant-offset/equal-rate clock models; not wire time or clean performance.',
        'offset_width_ns':{r:by_role[r]['conditional_clock_bounds']['conditional_interval_width_ns'] for r in by_role},
        'figure_files':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in targets[:2]],
        'isolation_qualified':False,'performance_qualified':False,'GPU_execution':False}
    targets[2].write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'figure':str(targets[0]),'conditional_overlap_bounds_ns':overlap,'isolation_qualified':False}))


if __name__=='__main__':main(sys.argv[1])
