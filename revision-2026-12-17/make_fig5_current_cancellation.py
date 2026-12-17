# Fig. 5: original analytic calculation and publication layout; terminology only.
import io, base64, hashlib, json, contextlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'STIXGeneral', 'mathtext.fontset':'stix',
    'font.size':9, 'axes.labelsize':10, 'axes.titlesize':10,
    'xtick.labelsize':9, 'ytick.labelsize':9, 'legend.fontsize':8.5,
    'axes.linewidth':.7, 'lines.linewidth':1.2, 'pdf.fonttype':42,
    'xtick.major.size':3, 'ytick.major.size':3, 'axes.labelpad':2})

env={}
with contextlib.redirect_stdout(io.StringIO()):
    exec("import numpy as np\nimport matplotlib.pyplot as plt\nfrom matplotlib.gridspec import GridSpec\n\n# ============================================================\n# Figure 6: selective -> collective clamping\n#\n# Effective isolated-channel representation.\n#\n# Directly realized for L_M = 1.\n# For a finite normal segment, interpret\n#       epsilon -> epsilon_q\n#       Gamma   -> Gamma_q\n# for an isolated normal mode q.\n# ============================================================\n\n# -------------------------\n# Parameters\n# -------------------------\nt = 1.0\nGamma = 0.10 * t\nt_perp = 0.16 * t\n\n# Only epsilon is changed between the two panels.\nepsilon_off = 0.10 * t\nepsilon_res = 0.0\n\ntheta = np.linspace(0.0, 2.0 * np.pi, 1001)\n\n\n# ============================================================\n# Basic analytic functions\n# ============================================================\n\ndef detuned_branches(theta, epsilon, Gamma):\n    s = np.sin(theta / 2.0)\n    rad = np.sqrt(\n        epsilon**4\n        + 4.0 * epsilon**2 * Gamma**2\n        + 4.0 * Gamma**4 * s**2\n    )\n    em2 = (epsilon**2 + 2.0 * Gamma**2 - rad) / 2.0\n    ep2 = (epsilon**2 + 2.0 * Gamma**2 + rad) / 2.0\n    em = np.sqrt(np.maximum(em2, 0.0))\n    ep = np.sqrt(np.maximum(ep2, 0.0))\n    return em, ep\n\n\ndef helicity_split(e, t_perp):\n    E1 = e + t_perp\n    E2 = np.abs(e - t_perp)\n    return E1, E2\n\n\ndef equilibrium_contribution(e, t_perp):\n    return -np.maximum(e, t_perp)\n\n\ndef thresholds(epsilon, Gamma):\n    root = np.sqrt(epsilon**2 + 4.0 * Gamma**2)\n    t1 = (root - np.abs(epsilon)) / 2.0\n    t2 = (root + np.abs(epsilon)) / 2.0\n    t3 = np.sqrt(epsilon**2 + 2.0 * Gamma**2)\n    return t1, t2, t3\n\n\n# ============================================================\n# Data: off resonance\n# ============================================================\nem_off, ep_off = detuned_branches(theta, epsilon_off, Gamma)\nEm1_off, Em2_off = helicity_split(em_off, t_perp)\nEp1_off, Ep2_off = helicity_split(ep_off, t_perp)\ncalEm_off = equilibrium_contribution(em_off, t_perp)\ncalEp_off = equilibrium_contribution(ep_off, t_perp)\nt1_off, t2_off, t3_off = thresholds(epsilon_off, Gamma)\n\n# ============================================================\n# Data: resonance\n# ============================================================\nem_res, ep_res = detuned_branches(theta, epsilon_res, Gamma)\nEm1_res, Em2_res = helicity_split(em_res, t_perp)\nEp1_res, Ep2_res = helicity_split(ep_res, t_perp)\ncalEm_res = equilibrium_contribution(em_res, t_perp)\ncalEp_res = equilibrium_contribution(ep_res, t_perp)\nt1_res, t2_res, t3_res = thresholds(epsilon_res, Gamma)\n\n# ============================================================\n# Sanity checks\n# ============================================================\nprint(\"OFF resonance\")\nprint(f\"  epsilon/t = {epsilon_off/t:.4f}\")\nprint(f\"  t1/t      = {t1_off/t:.6f}\")\nprint(f\"  t_perp/t  = {t_perp/t:.6f}\")\nprint(f\"  t2/t      = {t2_off/t:.6f}\")\nprint(f\"  t3/t      = {t3_off/t:.6f}\")\nprint(\"  selective corridor?\", t1_off < t_perp < t2_off)\nprint(\"\\nRESONANCE\")\nprint(f\"  t1=t2     = {t1_res/t:.6f}\")\nprint(f\"  t3/t      = {t3_res/t:.6f}\")\nprint(\"  complete clamping?\", t_perp > t3_res)\n\n\n# ============================================================\n",env)
th=env['theta']/np.pi
fig=plt.figure(figsize=(7.1,3.8))
g=fig.add_gridspec(2,3,left=.095,right=.99,bottom=.13,top=.81,wspace=.48,hspace=.19,height_ratios=[1.2,1])
tops=[fig.add_subplot(g[0,i]) for i in range(2)]
bottoms=[fig.add_subplot(g[1,i]) for i in range(2)]
for i,tag in enumerate(['off','res']):
    ax=tops[i]
    for key,c,ls,l in [('Em1','#1f77b4','-',r'$e_1+t_\perp$'),('Em2','#1f77b4','--',r'$|e_1-t_\perp|$'),('Ep1','#ff7f0e','-',r'$e_2+t_\perp$'),('Ep2','#ff7f0e','--',r'$|e_2-t_\perp|$')]:
        ax.plot(th,env[key+'_'+tag],c=c,ls=ls,label=l)
    ax.axhline(.16,c='.45',ls=':',lw=.8)
    ax.set(xlim=(0,2),ylim=(0,.355));ax.set_xticks([0,1,2]);ax.tick_params(labelbottom=False)
    ax.set_title(['(a) Off resonance','(b) Resonance'][i],loc='left',pad=35)
    if i==0:ax.set_ylabel(r'$E/t$')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.32),ncol=2,frameon=False,fontsize=7.5,handlelength=1,columnspacing=.6,labelspacing=.08)
    ax=bottoms[i]
    ax.plot(th,env['calEm_'+tag],c='#1f77b4',lw=1.8,label=r'$\mathcal{E}_1$')
    ax.plot(th,env['calEp_'+tag],c='#ff7f0e',lw=1.3,ls='--' if i else '-',label=r'$\mathcal{E}_2$')
    ax.set(xlim=(0,2),xlabel=r'$\theta/\pi$',ylim=(-.176,-.144));ax.set_xticks([0,1,2]);ax.set_yticks([-.17,-.16,-.15])
    if i==0:ax.set_ylabel(r'$\mathcal{E}/t$')
    ax.legend(loc='lower right',frameon=False,fontsize=8,handlelength=1.2)
    ax.text(.5,.86,['Selective cancellation','Complete cancellation'][i],transform=ax.transAxes,ha='center',fontsize=8.5)
ax=fig.add_subplot(g[:,2]); eps=np.linspace(0,.3,600); t1,t2,t3=env['thresholds'](eps,.1)
for a,b,c in [(0,t1,'#1f77b4'),(t1,t2,'#ff7f0e'),(t2,t3,'#2ca02c'),(t3,.35,'#777777')]:ax.fill_between(eps,a,b,color=c,alpha=.12)
for y,c,l in [(t1,'#1f77b4',r'$t_{\perp,1}$'),(t2,'#ff7f0e',r'$t_{\perp,2}$'),(t3,'#2ca02c',r'$t_{\perp,3}$')]:ax.plot(eps,y,c=c,label=l)
ax.set(xlim=(0,.3),ylim=(0,.35),xlabel=r'$|\epsilon_{q_0}^{\mathrm{M}}|/t$',ylabel=r'$t_\perp/t$');ax.set_xticks([0,.1,.2,.3]);ax.set_yticks([0,.1,.2,.3]);ax.set_title('(c) Detuning map',loc='left',pad=12)
for x,y,txt in [(.19,.025,'Branch switching'),(.14,.14,'One branch active\n'+r'(smooth-$\pi$)'),(.18,.328,'Complete cancellation')]:ax.text(x,y,txt,ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
lo,hi=env['thresholds'](np.array([.15]),.1)[1:]
ax.annotate('Partial\ncancellation',xy=(.15,float((lo[0]+hi[0])/2)),xytext=(.22,.264),ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1),arrowprops=dict(arrowstyle='->',lw=.65,color='.35',shrinkA=2,shrinkB=0))
ax.legend(loc='center right',bbox_to_anchor=(1,.35),frameon=False,fontsize=8)

fig.canvas.draw()
renderer=fig.canvas.get_renderer()
checks=[]
for ax in fig.axes:
    for txt in ax.texts:
        bb=txt.get_window_extent(renderer)
        ab=ax.get_window_extent(renderer)
        checks.append((txt.get_text(),bool(bb.x0>=ab.x0 and bb.x1<=ab.x1 and bb.y0>=ab.y0 and bb.y1<=ab.y1)))
buf=io.BytesIO()
fig.savefig(buf,format='pdf',dpi=600)
raw=buf.getvalue()
print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(),size=len(raw),checks=checks,base64=base64.b64encode(raw).decode())))
