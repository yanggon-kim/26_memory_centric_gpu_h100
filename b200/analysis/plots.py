"""Figures from committed analysis inputs. Run: /workspace/envs/plot/bin/python b200/analysis/plots.py"""
import glob, json, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
A = "b200/analysis/"; OUT = A + "figures/"
import os; os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "svg.hashsalt": "b200"})
mk = dict(lw=2, marker="o", ms=7, mec="white", mew=1.5, solid_capstyle="round")
def save(fig, n): fig.savefig(OUT + n + ".png", dpi=160, bbox_inches="tight"); plt.close(fig)
R = [r for f in [A + "p2_ratios.json"] + sorted(glob.glob(A + "p6_ratios_*.json")) for r in json.load(open(f)) if r["corpus"] == "bridge" and r["L"] == 4096]
P8 = {(r["model"], r["B"]): [] for f in glob.glob(A + "p8_ratios_*.json") for r in json.load(open(f))}
for f in sorted(glob.glob(A + "p8_ratios_*.json")):
    for r in json.load(open(f)): P8[r["model"], r["B"]].append(r)
for f in sorted(glob.glob(A + "p8sm64_ratios_*.json")):   # 64 SMs came from separate starts: rescale to the main session's full GPU
    for r in json.load(open(f)):
        q = P8[r["model"], r["B"]]; k = q[0]["ms"]["T148"] / r["ms"]["T148"]
        if r["sms"] == 64: q.append({**r, "ms": {n: v * k if "148" not in n else q[0]["ms"][n] for n, v in r["ms"].items()}})
cases = sorted({(float(r["model"][:-1]), r["B"], r["model"]) for r in R})
# 1. step time against the tuned full GPU
nc = 4; nr = -(-len(cases) // nc); fig, ax = plt.subplots(nr, nc, figsize=(12, 2.9 * nr), sharex=True, sharey=True, squeeze=False)
for a in ax.flat[len(cases):]: a.axis("off")
for a, (_, B, m) in zip(ax.flat, cases):
    old = sorted((r for r in R if (r["model"], r["B"]) == (m, B)), key=lambda r: r["sms"]); q = sorted(P8.get((m, B), []), key=lambda r: r["sms"]) or old; base = q[0]["ms"]["T148"]; x = [r["sms"] for r in q] + [148]
    a.axhline(5, color=INK2, lw=1.5, ls=(0, (4, 3)), zorder=1)
    if q is not old: a.plot([r["sms"] for r in old] + [148], [100 * r["fair"][0] for r in old] + [0], color="#9a9a9a", lw=1.5, ls=(0, (2, 2)), label="Tuned, first round")
    for k, c, l in (("S", ORANGE, "Stock kernels"), ("X", AQUA, "Full-GPU tuning, reused"), ("T", BLUE, "Tuned for this SM count")):
        a.plot(x, [100 * (r["ms"][f"{k}{r['sms']}"] / base - 1) for r in q] + [100 * (q[0]["ms"]["S148" if k == "S" else "T148"] / base - 1)], color=c, label=l, **mk)
    a.set_title(f"{m}, batch {B}", loc="left", fontsize=10); a.set_xticks([56, 72, 88, 112, 148]); a.set_ylim(-3, 60)
ax[0][0].annotate("5% limit", (148, 5), (0, 4), textcoords="offset points", ha="right", color=INK2, fontsize=8)
for r in ax: r[0].set_ylabel("Slower than tuned full GPU (%)")
for a in ax.flat[max(0, len(cases) - nc):len(cases)]: a.set_xlabel("SMs in use"); a.tick_params(labelbottom=True)
h, l = max((a.get_legend_handles_labels() for a in ax.flat), key=lambda t: len(t[1])); fig.legend(h, l, ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(.05, 1.0)); fig.suptitle("Decode step time by SM count, 4K prompts", x=.055, y=1.04, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, .96)); save(fig, "step_time_by_sms")
# 2. ceilings, 3. request patterns
def table(path, start):
    t = []; on = False
    for l in open(path):
        if l.startswith(start): on = True
        elif on and not l.startswith("|"): break
        if on and not l.startswith("|--"): t.append([c.strip() for c in l.strip().strip("|").split("|")])
    return t
t = table(A + "p3_roofline.md", "| SMs |")[1:]; fig, a = plt.subplots(figsize=(5.6, 3.6)); x = [int(r[0]) for r in t]
for i, c, l in ((2, BLUE, "Memory read bandwidth"), (1, ORANGE, "Matrix compute (BF16)")): a.plot(x, [100 * float(r[i]) / float(t[0][i]) for r in t], color=c, label=l, **mk)
a.set_ylim(0, 110); a.set_xticks(x); a.set_xlabel("SMs in use"); a.set_ylabel("Share of full GPU (%)"); a.legend(frameon=False, loc="lower right"); a.set_title("Memory bandwidth holds as SMs are removed; compute falls", loc="left", fontsize=11); save(fig, "ceilings")
t = table(A + "p5_requests.md", "| pattern |"); x = [int(c.split()[0]) for c in t[0][1:-1]]; fig, a = plt.subplots(figsize=(5.6, 3.6))
for k, c, l in (("16 B, 4 loads, 8 blocks/SM", BLUE, "8 blocks per SM"), ("16 B, 4 loads, 4 blocks/SM", ORANGE, "4 blocks per SM"), ("16 B, 4 loads, 2 blocks/SM", AQUA, "2 blocks per SM")):
    a.plot(x, [float(v) for v in next(r for r in t if r[0] == k)[1:-1]], color=c, label=l, **mk)
a.set_ylim(0, 8); a.set_xticks(x); a.set_xlabel("SMs in use"); a.set_ylabel("Useful read bandwidth (TB/s)"); a.legend(frameon=False, loc="lower right"); a.set_title("Fewer SMs need more parallel requests per SM", loc="left", fontsize=11); save(fig, "request_patterns")
