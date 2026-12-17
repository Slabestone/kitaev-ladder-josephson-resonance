#!/usr/bin/env python3
"""Connected-fill Fig.2 with manuscript 0/π/topo colors; keep current green."""
import csv
import hashlib
import tempfile, base64, json
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from matplotlib.path import Path as MarkerPath
from matplotlib.patches import PathPatch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import patheffects

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'fig2_finiteT_uniform_grid_20261215_classes.npz'
CURVES = HERE / 'dressed_resonance_curves_semiinfinite_20261213.csv'
EXPECTED = 'c322ddd092bb7ab0c0e31046208d217f830bd0f386e952b78323736ea913db25'
STEM = 'fig2_discontinuous_CPR_20261215'
# Manuscript Fig.2: pale yellow / purple / blue; green kept from vivid series.
COLORS = ['#ffffb2', '#963CC2', '#3333ff', '#079D50']
EDGES = ['#d4c878', '#7E28A6', '#2222cc', '#068040']
LABELS = [r'$0$-junction', r'$\pi$-junction', r'Discontinuous $2\pi$-periodic CPR', r'Mixed discontinuous--$\pi$ response']
RES = '#C0392B'
LW, HALO, DOT = 1.55, 2.6, 1.35


def fill_interior(ax, mu, tp, m, color):
    cells = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    paths = []
    for i in range(len(mu) - 1):
        ends = np.flatnonzero(np.diff(np.r_[False, cells[i], False].astype(int)))
        for lo, hi in zip(ends[::2], ends[1::2]):
            l, r = mu[i], mu[i + 1]
            b, t = tp[lo], tp[hi]
            paths.append(MarkerPath([(l, b), (r, b), (r, t), (l, t), (l, b)], [1, 2, 2, 2, 79]))
    if paths:
        ax.add_patch(PathPatch(MarkerPath.make_compound_path(*paths), facecolor=color,
                               edgecolor='none', linewidth=0, antialiased=False, zorder=1))
    return int(cells.sum())


def main():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EXPECTED
    z = np.load(SOURCE, allow_pickle=False)
    with CURVES.open() as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 10,
                         'axes.labelsize': 11, 'axes.linewidth': 0.8, 'pdf.fonttype': 42})
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.7))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.215, top=0.875, wspace=0.17)
    halo = [patheffects.Stroke(linewidth=HALO, foreground='white'), patheffects.Normal()]
    for ax, lm in zip(axs, (4, 5)):
        tag = f'LM{lm}'
        mu, tp = z[tag + '_mu'], z[tag + '_tp']
        a, critical = z[tag + '_display_class'], z[tag + '_critical']
        X, Y = np.meshgrid(mu, tp, indexing='ij')
        components, _ = label(a == 3, structure=np.ones((3, 3), int))
        anchored = np.unique(components[:, tp == 0])
        anchored = anchored[anchored != 0]
        island = (a == 3) & ~np.isin(components, anchored)
        assert int(island.sum()) == {4: 5, 5: 3}[lm]
        for k in range(4):
            m = (a == k) & ~island
            fill_interior(ax, mu, tp, m, COLORS[k])
            ax.scatter(X[m], Y[m], s=DOT ** 2, c=COLORS[k], marker='s', edgecolors='none',
                       linewidths=0, zorder=2, rasterized=False)
        # Detached mixed candidates intentionally left blank, not reclassified.
        x = np.linspace(-0.2, 3.2, 800)
        for y in (np.abs(2 - np.abs(x)), 2 + np.abs(x)):
            ax.plot(x, y, color='black', lw=1, zorder=6)
        for q in sorted({int(r['q']) for r in rows if int(r['LM']) == lm}):
            for eta in (1, -1):
                sub = sorted((r for r in rows if int(r['LM']) == lm and int(r['q']) == q and int(r['eta']) == eta),
                             key=lambda r: float(r['tp']))
                good = [r['status'] in ('decoupled_anchor', 'semi_infinite_bound') for r in sub]
                xs = [float(r['mu']) if g else np.nan for r, g in zip(sub, good)]
                ys = [float(r['tp']) if g else np.nan for r, g in zip(sub, good)]
                if xs:
                    line, = ax.plot(xs, ys, color=RES, lw=LW, ls='-', zorder=7)
                    line.set_path_effects(halo)
        ax.tick_params(direction='in', top=True, right=True, length=3)
        ax.set(xlim=(0.0, 3.18), ylim=(-0.022, 2.12), xticks=[0, 1, 2, 3], yticks=[0, 1, 2],
               xlabel=r'$\mu/t$')
        ax.set_title(fr'({chr(97 + lm - 4)}) $L_{{\rm M}}={lm}$', loc='left', fontsize=11)
    axs[0].set_ylabel(r'$t_\perp/t$')
    handles = [Line2D([], [], ls='none', marker='s', markersize=6, markerfacecolor=COLORS[k],
                      markeredgecolor=EDGES[k], markeredgewidth=0.55, label=LABELS[k]) for k in range(4)]
    lines = [Line2D([], [], color='black', lw=1, label='Bulk gap closing'),
             Line2D([], [], color=RES, lw=LW, ls='-', label='Dressed resonance')]
    for line in lines[1:]:
        line.set_path_effects(halo)
    legend = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1), ncol=4, frameon=False,
                        fontsize=8.1, handlelength=1.3, handletextpad=0.45, columnspacing=1.0)
    fig.canvas.draw()
    bounds = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    assert 0 <= bounds.x0 < bounds.x1 <= 1, bounds
    print(json.dumps({'legend_bounds': list(bounds.bounds)}), flush=True)
    fig.legend(handles=lines, loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=2, frameon=False,
               fontsize=8.5, handlelength=2.4, columnspacing=1.2)
    for ext in ('pdf',):
        out = Path(tempfile.gettempdir()) / f'{STEM}.{ext}'
        fig.savefig(out, dpi=300 if ext == 'png' else None)
        b=out.read_bytes()
        print(json.dumps(dict(name=out.name,data=base64.b64encode(b).decode(),sha256=hashlib.sha256(b).hexdigest(),size=len(b))),flush=True)
    plt.close(fig)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EXPECTED
    print(json.dumps({'verified_class_sha256': EXPECTED,'colors':COLORS,'lw':LW,'halo':HALO}),flush=True)


if __name__ == '__main__':
    main()
