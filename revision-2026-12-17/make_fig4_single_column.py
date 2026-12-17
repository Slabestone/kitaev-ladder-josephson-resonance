#!/usr/bin/env python3
"""Single-column Fig. 4 from unchanged archived numerical arrays (2026-10-10).
Usage: python3 make_fig4_single_column.py [--output PATH] [--transport]
"""
from pathlib import Path
from io import BytesIO
import argparse, base64, hashlib, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=base/"figures/fig4_resonance_energy_singlecolumn.pdf")
parser.add_argument("--transport", action="store_true")
args = parser.parse_args()
path = base/"figure4_data.npz"
raw = path.read_bytes()
assert hashlib.sha256(raw).hexdigest() == "a70c439a132a1ed65edc2568294f5ca1efc8da885bcd7ee82cf71c7a4703c729"
with np.load(BytesIO(raw), allow_pickle=False) as d:
    ma, mc, ja, jc = [d[k] for k in ("mu_a","mu_c","J1_a","J1_c")]
    phis, gs, jg = [d[k] for k in ("phi","Gamma","J1_inset")]
    theta, eo, er = [d[k] for k in ("theta","energy_off","energy_res")]
assert np.allclose(phis, [np.pi,2*np.pi/3,np.pi/2,np.pi/3])
assert np.all(jg > 0) and np.all(np.sqrt(2)*gs < .1)
# Compare the two original phi=pi/3 scans at shared sampling points.
i,j = np.where(np.isclose(ma[:,None],mc[None,:],rtol=0,atol=1e-12))
shared_error = float(np.max(np.abs(ja[i]-jc[3,j])))
assert np.allclose(ja[i],jc[3,j],rtol=1e-6,atol=1e-9)
slope = float(np.polyfit(np.log(gs),np.log(jg),1)[0])
assert abs(eo[np.argmin(abs(theta))]) < 1e-12 and abs(er[np.argmin(abs(theta))]) < 1e-12
plt.rcParams.update({
    "font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":9,
    "axes.labelsize":10,"axes.titlesize":10,"xtick.labelsize":9,
    "ytick.labelsize":9,"legend.fontsize":8.5,"axes.linewidth":.7,
    "lines.linewidth":1.2,"pdf.fonttype":42,"axes.labelpad":2,
    "xtick.major.size":3,"ytick.major.size":3})
fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.58), gridspec_kw={'width_ratios': [1.25, 1]})
fig.subplots_adjust(left=.15, right=.98, bottom=.32, top=.84, wspace=.58)
for ax, title in zip(axes, ['(a) Phase dependence', '(b) Josephson energy']):
    ax.set_title(title, loc='left', fontsize=9.5, pad=12)
# Shift only the right panel title enough to fit the single-column canvas.
axes[1]._left_title.set_x(-.16)

ax = axes[0]
for y, l in zip(jc, [r'$\phi=\pi$', r'$\phi=2\pi/3$', r'$\phi=\pi/2$', r'$\phi=\pi/3$']):
    ax.plot(mc, y * 1e3, label=l)
ax.axhline(0, c='.6', lw=.65)
ax.set(xlim=(-.5, 1.5), xlabel=r'$\mu_{\rm M}/t$', ylabel=r'$J_1/t\ (10^{-3})$')
ax.set_xticks([0, 1]); ax.yaxis.set_major_locator(MaxNLocator(3))
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center',
           bbox_to_anchor=((ax.get_position().x0 + ax.get_position().x1) / 2, .002),
           frameon=False, ncol=2, fontsize=8, handlelength=.8,
           columnspacing=.5, labelspacing=.08, handletextpad=.3)

ax = axes[1]
ax.plot(theta / np.pi, eo * 1e3, c='#1f77b4', label=r'$\mu_{\rm M}/t=0.3$')
ax.plot(theta / np.pi, er * 1e3, c='#d62728', label=r'$\mu_{\rm M}/t=0$')
ax.axhline(0, c='.6', lw=.6)
ax.set(xlim=(-1, 1), xlabel=r'$\theta/\pi$', ylabel=r'$\Delta E_{\rm GS}/t\ (10^{-3})$')
ax.set_xticks([-1, 0, 1]); ax.yaxis.set_major_locator(MaxNLocator(3))
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center',
           bbox_to_anchor=((ax.get_position().x0 + ax.get_position().x1) / 2, .002),
           frameon=False, fontsize=8, handlelength=1.1, labelspacing=.05)
pdf = BytesIO()
fig.savefig(pdf,format="pdf",metadata={"CreationDate":None,"ModDate":None})
buf = pdf.getvalue()
audit = dict(shared_points=len(i), max_shared_error=shared_error, slope=slope,
             theta_min_off=float(theta[np.argmin(eo)]/np.pi),
             theta_min_near=float(theta[np.argmin(er)]/np.pi),
             sha256=hashlib.sha256(buf).hexdigest(), bytes=len(buf))
if args.transport:
    preview=BytesIO();fig.savefig(preview,format="png",dpi=180)
    audit["pdf_base64"]=base64.b64encode(buf).decode()
    audit["png_base64"]=base64.b64encode(preview.getvalue()).decode()
else:
    args.output.write_bytes(buf)
print(json.dumps(audit))
