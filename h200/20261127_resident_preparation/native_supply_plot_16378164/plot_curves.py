"""Plot already qualified intervals; no statistical recomputation or GPU work."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'native_supply_review_16378164/results/external_review.json'
raw=SOURCE.read_bytes();data=json.loads(raw)
assert data['qualified_curve_count']==10 and data['inputs_unchanged']
fig,axes=plt.subplots(1,2,figsize=(10.5,4),sharex=True)
colors=dict(stream='#0072b2',stride17='#d55e00',gather='#009e73',paged128='#cc79a7')
for ax,size in zip(axes,(1,512)):
    for pattern,color in colors.items():
        curve=next(c for c in data['curves'] if c['condition']==f'{pattern}_{size}mib')
        points=sorted(curve['points'][:3],key=lambda p:p['actual_sm_count'])
        rates=[p['useful_payload_GB_s'] for p in points]
        y=[r['value'] for r in rates]
        ax.errorbar([p['actual_sm_count'] for p in points],y,
            yerr=[[r['value']-r['ci95'][0] for r in rates],
                  [r['ci95'][1]-r['value'] for r in rates]],
            color=color,marker='o',capsize=3,label=pattern,linewidth=1.5)
        end=curve['points'][3]['useful_payload_GB_s']
        ax.scatter([132],[end['value']],color=color,marker='x',s=45,zorder=5)
    ax.set_title(f'{size} MiB input footprint')
    ax.set_xlabel('Actual granted SMs');ax.set_xticks([40,80,132])
    ax.set_ylabel('Useful payload rate (GB/s)')
    ax.set_ylim(bottom=0);ax.grid(alpha=.2)
axes[0].legend(frameon=False,fontsize=9)
fig.suptitle('H200 native service on GPU 3f473dd6',fontsize=13)
fig.text(.5,.01,'3 acquisitions × 10 trials per cell; 95% intervals; × = full end control. Standalone payload rates.',
         ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,.94))
fig.savefig(HERE/'analysis/native_service.png',dpi=180)
fig.savefig(HERE/'analysis/native_service.pdf')
(HERE/'results/provenance.json').write_text(json.dumps(dict(
    source=str(SOURCE),source_sha256=hashlib.sha256(raw).hexdigest(),
    scope='Visualization of existing qualified estimates, no new measurement or statistical recomputation. '
          'Only the eight stream/stride/gather/paged useful-payload curves are plotted; '
          'FMA and pointer curves remain in the complete numerical report. '
          'Payload rates do not establish physical HBM bandwidth, model throughput or serving goodput.'),indent=2)+'\n')
