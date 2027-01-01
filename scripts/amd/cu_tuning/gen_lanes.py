"""Lane files for the primary campaign. usage: gen_lanes.py <gpu> <tag> -> lanes/<gpu>_<tag>_*.txt"""
import sys
gpu, tag = sys.argv[1:3]
D = '/work1/proj_blaisetine/yanggon/cut_locks'
CELLS = [('32B', 8, 4096), ('32B', 1, 4096), ('14B', 8, 4096), ('7B', 8, 4096), ('7B', 32, 4096), ('7B', 1, 4096), ('7B', 64, 4096), ('1.5B', 8, 4096), ('1.5B', 1, 4096),
         ('7B', 8, 1024), ('7B', 1, 1024), ('1.5B', 8, 1024), ('1.5B', 1, 1024)]
name = lambda c: f'{c[0]}_B{c[1]}_L{c[2]}'
lock = lambda c: f'{D}/{gpu}_{tag}_{name(c)}.json'
arg = lambda c: f'--model {c[0]} --B {c[1]} --L {c[2]} --lock {lock(c)}'
tune = lambda c: f'{{py}}/tune.py {arg(c)} --out {{root}}/tune_{name(c)}.jsonl'
conf = lambda c, s: f'{{py}}/confirm.py {arg(c)} --start {s} --out {{root}}/confirm_{name(c)}_s{s}.jsonl'
w = lambda f, l: open(f'lanes/{gpu}_{tag}_{f}.txt', 'w').write('\n'.join(l) + '\n')
if gpu == 'mi325x':      # one 8-GPU node: each lane carries a whole cell
    w('all', [' && '.join([tune(c)] + [conf(c, s) for s in range(3)]) for c in [CELLS[6], CELLS[0], CELLS[4], CELLS[2], CELLS[1], *CELLS[3:4], CELLS[5], *CELLS[7:]]])     # longest first
else:
    big, small = CELLS[:2], CELLS[2:]
    w('tuneA', [tune(c) for c in big])
    w('tuneB', [tune(c) for c in (CELLS[3], CELLS[2], CELLS[5], CELLS[7], CELLS[8], *CELLS[9:])])
    w('tuneC', [tune(c) for c in (CELLS[4], CELLS[6])])
    for s in range(3):
        w(f'confA{s}', [conf(c, s) for c in big])
        w(f'confB{s}', [conf(c, s) for c in (CELLS[3], CELLS[2], CELLS[5], CELLS[7], CELLS[8], *CELLS[9:])])
        w(f'confC{s}', [conf(c, s) for c in (CELLS[4], CELLS[6])])
if gpu != 'mi325x':
    full = 304 if gpu == 'mi300x' else 256
    T = '/work1/proj_blaisetine/yanggon/cut_text/wt2_test_qwen25.json'
    Q = {304: '264,224,192,160,152,128', 256: '224,192,160,128'}[full]
    w('qual', [f'{{py}}/quality.py {arg(c).replace("--L 4096 ", "")} --counts {Q} --batches {32 // c[1]} --text {T} --out {{root}}/quality_{name(c)}.jsonl' for c in (CELLS[3], CELLS[0], CELLS[1], CELLS[2], CELLS[5])])
    w('sens', [f'{{py}}/sens.py {arg(c)} --counts {",".join(map(str, (full * 3 // 4 // 32 * 32, full // 2)))} --start {s} --out {{root}}/sens_{name(c)}_s{s}.jsonl' for s in range(3) for c in (CELLS[3], CELLS[0])])
    w('serve', [f'{{py}}/serve.py --model 7B --counts {full * 3 // 4 // 32 * 32},{full // 2} --start {s} --lock {D}/{gpu}_{tag}_7B_B{{B}}_L4096.json --out {{root}}/serve_7B_s{s}.jsonl' for s in range(3)])
