"""Lanes of the repeat with the fixed attention kernel (design A20). usage: gen_fix.py -> lanes/<gpu>_r3f_*.txt
Same locks as r3d / r3e (batch 1: v1, v2, r3c). Starts 3-5 are session one, 6-8 session two."""
D = '/work1/proj_blaisetine/yanggon/cut_locks'
T = '/work1/proj_blaisetine/yanggon/cut_text/wt2_test_qwen25.json'
CELLS = [('7B', 64), ('32B', 8), ('7B', 32), ('14B', 8), ('7B', 8), ('1.5B', 8), ('7B', 1), ('32B', 1)]
G = {'mi300x': ('r3d', 'v1', '160,152', '224,160,152', (340, 1400)), 'mi325x': ('r3d', 'v2', '160,152', '224,160,152', (340, 1400)), 'mi350x': ('r3e', 'r3c', '192,128', '192,128', (450, 1800))}
w = lambda f, l: open(f'lanes/{f}.txt', 'w').write('\n'.join(l) + '\n')
for g, (tag, t1, h, q, (s32, s7)) in G.items():
    lock = lambda m, B: f'{D}/{g}_{t1 if B == 1 else tag}_{m}_B{B}_L4096.json'
    la = lambda m, B: f'--model {m} --B {B} --lock {lock(m, B)}'
    conf = lambda s: [f'{{py}}/confirm.py {la(m, B)} --L 4096 --counts {h} --arms S,T --start {s} --out {{root}}/confirm_{m}_B{B}_L4096_s{s}.jsonl' for m, B in CELLS]
    serve = [f'{{py}}/serve.py --model 7B --counts {q} --start {s} --budget {b} --lock {D}/{g}_{tag}_7B_B{{B}}_L4096.json --lock1 {lock("7B", 1)} --out {{root}}/serve_7B_b{b}_s{s}.jsonl'
             for s, b in ((0, 8192), (1, 8192), (2, 8192), (0, 256), (0, 512), (0, 1024), (0, 2048))]
    qual = [f'{{py}}/quality.py {la(m, B)} --counts {q} --batches {max(1, 32 // B)} --text {T} --out {{root}}/quality_{m}_B{B}.jsonl' for m, B in (('7B', 8), ('32B', 8), ('14B', 8), ('7B', 32))]
    sust = [f'{{py}}/confirm.py {la(m, 8)} --L 4096 --counts {h} --arms S,T --settle 0 --steps {n} --blocks 3 --start {s} --out {{root}}/sustained_{m}_B8_L4096_s{s}.jsonl' for s in range(3) for m, n in (('32B', s32), ('7B', s7))]
    sens = [f'{{py}}/sens.py {la(m, 8)} --counts {q} --start {s} --out {{root}}/sens_{m}_B8_L4096_s{s}.jsonl' for s in range(3) for m in ('7B', '32B')]
    if g == 'mi325x':
        # one 8-GPU node: session one with the follow-ups, session two with the extension
        by = lambda ss: [x for c in zip(*[conf(s) for s in ss]) for x in c]
        w(f'{g}_r3f_s1', by((3, 4, 5)) + serve + qual + sust + sens)
        w(f'{g}_r3f_s2', open('lanes/mi325x_ext_all.txt').read().splitlines() + by((6, 7, 8)))
    else:
        for s in range(3, 9):
            w(f'{g}_r3f_s{s}', conf(s))
        for k, v in dict(serve=serve[:3], serve2=serve[3:], qual=qual, sust=sust, sens=sens).items():
            w(f'{g}_r3f_{k}', v)
