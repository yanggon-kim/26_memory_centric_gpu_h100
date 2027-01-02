"""Markdown tables of the half-CU result. usage: report.py out.md final.json [final2.json ...] -- v1a.json [...]
The files before `--` are the reported cohorts (analyze.py output), the files after it the pre-Codex cohort used as the baseline."""
import json
import sys

GPUS = ('MI300X', 'MI325X', 'MI350X')


def load(paths):
    d = {}
    for p in paths:
        for c in json.load(open(p))['cells']:
            k = (next(g for g in GPUS if g in c['gpu']), c['model'], c['B'], c['L'])
            assert k not in d, f'{k} in two cohorts'
            d[k] = c
    return d


def pct(c, n):
    q = c['comparisons'].get(f'fair_{n}') if c else None
    return f"{100 * (q['ratio'] - 1):+.1f}% [{100 * (q['lo'] - 1):.1f}, {100 * (q['hi'] - 1):.1f}] {q['verdict']['5%']}" if q else '-'


def table(new, old):
    o = ['| GPU | Model | Batch | Prompt | Starts | Stock full, ms | Ours full, ms | Ours 50%, ms | 50% of stock full | Delay at 50% | Delay at 53% / 75% | Before, 50% |', '|' + '---|' * 12]
    for k in sorted(new, key=lambda k: (GPUS.index(k[0]), k[3], k[2], float(k[1][:-1]))):
        c, A = new[k], new[k]['arms']
        h, near = (128, 192) if k[0] == 'MI350X' else (152, 160)
        if f'T_{h}' not in A:
            continue
        m = lambda a: A[a]['ms']
        o.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(c['starts'])} | {m('S_F'):.2f} | {m('T_F'):.2f} | {m(f'T_{h}'):.2f} | {m(f'T_{h}') / m('S_F'):.2f} | {pct(c, h)} | {pct(c, near)} | {pct(old.get(k), h)} |")
    return '\n'.join(o) + '\n'


if __name__ == '__main__':
    i = sys.argv.index('--') if '--' in sys.argv else len(sys.argv)
    open(sys.argv[1], 'w').write(table(load(sys.argv[2:i]), load(sys.argv[i + 1:])))
