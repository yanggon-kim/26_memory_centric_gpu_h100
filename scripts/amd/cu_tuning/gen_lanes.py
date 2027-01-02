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
if gpu == 'mi325x' and tag == 'v2':      # second session: repair locks tuned on stalled streams, then starts 3-5
    v1 = lambda c: f'--base-lock {D}/mi325x_v1_{name(c)}.json --base-tune "/work1/proj_blaisetine/yanggon/results_amd/*mi325x_v1_job643800/tune_{name(c)}.jsonl"'
    w('all', [' && '.join([tune(c) + ' ' + v1(c)] + [conf(c, s) for s in (3, 4, 5)]) for c in [CELLS[6], CELLS[0], CELLS[4], CELLS[2], CELLS[1], CELLS[3], CELLS[5], *CELLS[7:]]])
elif gpu == 'mi325x':      # one 8-GPU node: each lane carries a whole cell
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
HALF = '256,192,128,96' if gpu == 'mi350x' else '304,224,160,152,128' if tag == 'r3d' else '304,224,152,128'      # round three (A7): the half-CU question; 160 added in A12
def half(cells, starts, t, first=True):
    return [' && '.join(([f'{{py}}/tune.py {a} --counts {HALF} --out {{root}}/tune_{name(c)}.jsonl'] if first else []) +
                        [f'{{py}}/confirm.py {a} --counts {HALF.split(",", 1)[1]} --start {s} --ablate L,P,A --out {{root}}/confirm_{name(c)}_s{s}.jsonl' for s in starts])
            for c in cells for a in [f'--model {c[0]} --B {c[1]} --L {c[2]} --lock {D}/{gpu}_{t}_{name(c)}.json']]
if tag.startswith('r3'):
    if tag == 'r3a':
        w('smoke', half([('7B', 8, 4096)], (0,), tag))
    elif gpu == 'mi325x':                # one 8-GPU node: half-CU cells, then the batch-1 and 1K cells of the v2 repair session
        rep = [c for c in CELLS if c[1] == 1 or c[2] == 1024]
        v1 = lambda c: f'--base-lock {D}/mi325x_v1_{name(c)}.json --base-tune "/work1/proj_blaisetine/yanggon/results_amd/*mi325x_v1_job643800/tune_{name(c)}.jsonl"'
        rlock = lambda c: f'{D}/mi325x_v2_{name(c)}.json'
        ra = lambda c: f'--model {c[0]} --B {c[1]} --L {c[2]} --lock {rlock(c)}'
        w('all', half([CELLS[6], CELLS[0], CELLS[4], CELLS[2], CELLS[3], CELLS[7]], (0, 1, 2), tag) +
          [' && '.join([f'{{py}}/tune.py {ra(c)} {v1(c)} --out {{root}}/tune_{name(c)}.jsonl'] + [f'{{py}}/confirm.py {ra(c)} --start {s} --out {{root}}/confirm_{name(c)}_s{s}.jsonl' for s in (3, 4, 5)]) for c in rep])
    else:
        w('A', half([CELLS[0]], (0, 1, 2), tag))
        w('B', half([CELLS[3], CELLS[7]] if tag in ('r3d', 'r3e') else [CELLS[3], CELLS[2], CELLS[7]], (0, 1, 2), tag))
        if tag in ('r3d', 'r3e'):
            w('E', half([CELLS[2]], (0, 1, 2), tag))
        w('C', half([CELLS[4], CELLS[6]], (0, 1, 2), tag))
        if gpu == 'mi350x' and tag != 'r3e':              # batch 1 loses only here
            w('D', half([CELLS[1], CELLS[5], CELLS[8]], (0, 1, 2), tag))
        if tag in ('r3c', 'r3d', 'r3e'):            # after the locks exist: quality, sustained energy, sensitivity, serving
            h, q3 = (128, 192) if gpu == 'mi350x' else ('160,152', 224)
            la = lambda c: f'--model {c[0]} --B {c[1]} --lock {D}/{gpu}_{tag}_{name(c)}.json'
            T = '/work1/proj_blaisetine/yanggon/cut_text/wt2_test_qwen25.json'
            C8 = [CELLS[3], CELLS[0], CELLS[2]]
            w('qual', [f'{{py}}/quality.py {la(c)} --counts {q3},{h} --batches {max(1, 32 // c[1])} --text {T} --out {{root}}/quality_{name(c)}.jsonl' for c in C8 + [CELLS[4]]])
            w('sust', [f'{{py}}/confirm.py {la(c)} --L 4096 --counts {h} --arms S,T --settle 0 --steps {n} --blocks 3 --start {s} --out {{root}}/sustained_{name(c)}_s{s}.jsonl'
                       for s in range(3) for c, n in ((CELLS[0], 300), (CELLS[3], 1200))])
            w('sens', [f'{{py}}/sens.py {la(c)} --counts {q3},{h} --start {s} --out {{root}}/sens_{name(c)}_s{s}.jsonl' for s in range(3) for c in (CELLS[3], CELLS[0])])
            b1 = f'{D}/{gpu}_{"r3c" if gpu == "mi350x" else "v1"}_7B_B1_L4096.json'
            w('serve', [f'{{py}}/serve.py --model 7B --counts {q3},{h} --start {s} --budget {b} --lock {D}/{gpu}_{tag}_7B_B{{B}}_L4096.json --lock1 {b1} --out {{root}}/serve_7B_b{b}_s{s}.jsonl'
                        for s, b in ((0, 8192), (1, 8192), (2, 8192), (0, 512), (0, 2048))])
    sys.exit()
full = 256 if gpu == 'mi350x' else 304
T = '/work1/proj_blaisetine/yanggon/cut_text/wt2_test_qwen25.json'
Q = {304: '264,224,192,160,152,128', 256: '224,192,160,128'}[full]
SUST = {('32B', 8, 4096): 300, ('7B', 8, 4096): 1100, ('32B', 1, 4096): 420, ('7B', 1, 4096): 1500}      # at least 5 s per window at full
qual = [f'{{py}}/quality.py {arg(c).replace("--L 4096 ", "")} --counts {Q} --batches {32 // c[1]} --text {T} --out {{root}}/quality_{name(c)}.jsonl' for c in (CELLS[3], CELLS[0], CELLS[1], CELLS[2], CELLS[5])]
sens = [f'{{py}}/sens.py {arg(c)} --counts {",".join(map(str, (full * 3 // 4 // 32 * 32, full // 2)))} --start {s} --out {{root}}/sens_{name(c)}_s{s}.jsonl' for s in range(3) for c in (CELLS[3], CELLS[0])]
sust = [f'{{py}}/confirm.py {arg(c)} --counts {Q} --arms S,T --settle 0 --steps {n} --blocks 3 --start {s} --out {{root}}/sustained_{name(c)}_s{s}.jsonl' for s in range(3) for c, n in SUST.items()]
serve = [f'{{py}}/serve.py --model 7B --counts {full * 3 // 4 // 32 * 32},{full // 2} --start {s} --lock {D}/{gpu}_{tag}_7B_B{{B}}_L4096.json --out {{root}}/serve_7B_s{s}.jsonl' for s in range(3)]
if gpu != 'mi325x':
    for k, v in dict(qual=qual, sens=sens, sust=sust, serve=serve).items():
        w(k, v)
elif tag == 'v2':
    open('lanes/mi325x_v2_all.txt', 'a').write('\n'.join(qual + sust + sens) + '\n')
    w('serve', serve)
