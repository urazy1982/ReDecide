"""Model-check, planning and heatmap figures from modelcheck.json."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

R = json.load(open(sys.argv[1])); OUT = sys.argv[2]
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})


def save(fig, name):
    fig.tight_layout(); fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)


# calibration: predicted vs observed per-item disagreement, binned by predicted
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for key, col, mk, lab in (('BF16_A', BLUE, 'o', 'BF16'), ('NVFP4_A', ORANGE, 's', 'NVFP4')):
    pred = np.array(R[key]['model']['_pred']) * 100; obs = np.array(R[key]['model']['_obs']) * 100
    edges = np.array([0, 0.1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50.01])
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (pred >= lo) & (pred < hi)
        if sel.sum() >= 3:
            xs.append(pred[sel].mean()); ys.append(obs[sel].mean()); ns.append(sel.sum())
    ax.plot(xs, ys, marker=mk, color=col, lw=1.4, ms=4.5, label=f"{lab} (r = {R[key]['model']['pearson']:.2f})")
ax.plot([0, 55], [0, 55], ls='--', color=INK2, lw=0.8)
ax.set_xlabel('Predicted per-item disagreement (%)'); ax.set_ylabel('Observed per-item disagreement (%)')
ax.set_xlim(0, 52); ax.set_ylim(0, 60); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper left')
save(fig, 'fig_calibration')

# planning: estimate spread vs number of restarts
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
for ax, key, col, lab in ((axes[0], 'BF16_A', BLUE, 'BF16, Route A'), (axes[1], 'NVFP4_A', ORANGE, 'NVFP4, Route A')):
    P = R[key]['planning']; ks = sorted(int(k) for k in P)
    m = [P[str(k)]['mean'] for k in ks]; lo = [P[str(k)]['p2_5'] for k in ks]; hi = [P[str(k)]['p97_5'] for k in ks]
    ax.fill_between(ks, lo, hi, color=col, alpha=0.25, lw=0)
    ax.plot(ks, m, marker='o', color=col, lw=1.4, ms=4)
    ax.set_xticks(ks); ax.set_xlabel('Number of fresh processes'); ax.set_ylabel('Restart choice\ndisagreement (%)')
    ax.set_title(lab, fontsize=8.5); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
save(fig, 'fig_planning')

# heatmap: choices of the 40 most unstable NVFP4 items, NVFP4 vs BF16
H = R['NVFP4_A']['heatmap']
Cn = np.array(H['choices']); Cb = np.array(R['BF16_A']['heatmap_on_nvfp4_items']); g = np.array(H['gold'])
cmap = ListedColormap(['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647', '#8c8c8c', '#3d3d3d'])
fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.3), sharex=True)
for ax, C, lab in ((axes[0], Cb, 'BF16'), (axes[1], Cn, 'NVFP4')):
    ax.imshow(C, aspect='auto', cmap=cmap, vmin=-0.5, vmax=9.5, interpolation='nearest')
    for j in range(C.shape[1]):
        for s in range(C.shape[0]):
            if C[s, j] == g[j]:
                ax.plot(j, s, marker='.', color='white', ms=2.2)
    ax.set_ylabel(f'{lab}\nprocess'); ax.set_yticks([0, 9, 19]); ax.set_yticklabels(['1', '10', '20'])
    for sp in ax.spines.values(): sp.set_visible(False)
axes[1].set_xlabel('The 40 questions with the highest NVFP4 restart disagreement (Step 5, Route A)')
axes[1].set_xticks([])
save(fig, 'fig_heatmap')
