"""Delay at half the CUs before and after the new kernels. usage: plot_half.py out.png final.json [...] -- v1.json [...]"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from report import GPUS, load

INK, MUTED, GRID, BLUE, GRAY = '#1f2328', '#5b6470', '#e4e7eb', '#2a6fdb', '#9aa3ad'
ROWS = [('1.5B', 8), ('7B', 8), ('14B', 8), ('32B', 8), ('7B', 32), ('7B', 64), ('7B', 1), ('32B', 1)]


def main(out, new, old):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': INK})
    f, axs = plt.subplots(1, 3, figsize=(12, 4.8), sharex=True, sharey=True)
    for ax, g in zip(axs, GPUS):
        h = 128 if g == 'MI350X' else 152
        for y, (m, B) in enumerate(ROWS):
            k = (g, m, B, 4096)
            v = lambda d, n: (lambda q: q and [100 * (q[x] - 1) for x in ('ratio', 'lo', 'hi')])(d.get(k, {'comparisons': {}})['comparisons'].get(f'fair_{n}'))
            a, b, c = v(old, h), v(new, h), v(new, 160) if g != 'MI350X' else None
            if a and b:
                ax.plot([a[0], b[0]], [y, y], color=GRID, lw=2, zorder=1, solid_capstyle='round')
            if a:
                ax.plot(a[0], y, 'o', color=GRAY, ms=8, mec='white', mew=1.5, zorder=2)
            if c:
                ax.plot(c[0], y, 'D', mfc='white', mec=BLUE, mew=1.6, ms=6.5, zorder=3)
            if b:
                ax.plot(b[1:], [y, y], color=BLUE, lw=2, zorder=3)
                ax.plot(b[0], y, 'o', color=BLUE, ms=9, mec='white', mew=1.5, zorder=4)
                ax.annotate(f'{b[0]:+.1f}%', (b[0], y), (0, 9), textcoords='offset points', ha='center', fontsize=8.5)
        ax.axvline(5, color=MUTED, lw=1, ls=(0, (2, 3)), zorder=0)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        ax.set_title(f'{g}  ·  {h} of {2 * h} CUs', loc='left', fontsize=11, fontweight='bold')
        ax.xaxis.grid(True, color=GRID, lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel('decode step slower than full GPU, %')
    axs[0].set_yticks(range(len(ROWS)), [f'{m}, batch {B}' for m, B in ROWS])
    axs[0].set_ylim(len(ROWS) - .4, -.8)
    axs[0].text(5.4, len(ROWS) - .55, '5% reference', fontsize=8, color=MUTED)
    L = lambda **k: plt.Line2D([], [], ls='', **k)
    f.legend(handles=[L(marker='o', color=GRAY, ms=8, label='half the CUs, first session kernels'), L(marker='o', color=BLUE, ms=9, label='half the CUs, final kernels (bar: 95% interval)'),
                      L(marker='D', mfc='white', mec=BLUE, mew=1.6, ms=6.5, label='53% of the CUs (160), final kernels')], loc='upper left', ncol=3, frameon=False, bbox_to_anchor=(.0, 1.0), fontsize=9)
    f.tight_layout(rect=(0, 0, 1, .93))
    f.savefig(out, dpi=160, facecolor='white')


if __name__ == '__main__':
    i = sys.argv.index('--')
    main(sys.argv[1], load(sys.argv[2:i]), load(sys.argv[i + 1:]))
