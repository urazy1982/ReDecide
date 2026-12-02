"""Drift, item-disagreement histogram and Step 6 control figures.

Usage: python make_figures4.py extended.json recomputed.json step6.json OUTDIR
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = json.load(open(sys.argv[1])); U = json.load(open(sys.argv[2])); S6 = json.load(open(sys.argv[3])); OUT = sys.argv[4]
BLUE, ORANGE, GREEN, INK, INK2, GRID = '#257de0', '#f47230', '#00b894', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})


def save(fig, name):
    fig.tight_layout(); fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
for ax, b, t in ((axes[0], 'step4', 'Step 4, Route A'), (axes[1], 'step5', 'Step 5, Route A')):
    for arm, col, mk in (('BF16', BLUE, 'o'), ('NVFP4', ORANGE, 's')):
        ids = R[b][arm]['A']['process_ids_time_order']; acc = R[b][arm]['A']['per_process_accuracy_pct']
        ax.plot([int(i.split('-')[1]) for i in ids], acc, marker=mk, color=col, lw=0.9, ms=3.5, label=arm)
    ax.set_title(t, fontsize=8.5); ax.set_xlabel('Acquisition position in block'); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel('Per-process accuracy (%)'); axes[1].legend(frameon=False, loc='center right')
save(fig, 'fig_drift')

fig, ax = plt.subplots(figsize=(3.5, 2.3)); bins = np.arange(0, 95, 5)
for arm, col, h, a in (('NVFP4', ORANGE, '////', 0.55), ('BF16', BLUE, None, 1.0)):
    d = np.array(R['step5'][arm]['A']['_item_disagreement']); d = d[d > 0]
    ax.hist(100 * d, bins=bins, color=col, alpha=a, label=f'{arm} ({len(d)} questions)', hatch=h, edgecolor='white', linewidth=0.5)
ax.set_xlabel('Per-item restart disagreement (%)'); ax.set_ylabel('Unstable questions')
ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], frameon=False)
save(fig, 'fig_hist')

fig, ax = plt.subplots(figsize=(3.5, 2.9))
pts = [('Step 5\nBF16', U['step5']['groups']['BF16_A']['restart_choice'], U['step5']['groups']['BF16_B']['restart_choice'], BLUE, 'o'),
       ('Step 5\nNVFP4', U['step5']['groups']['NVFP4_A']['restart_choice'], U['step5']['groups']['NVFP4_B']['restart_choice'], ORANGE, 's')]
x = 0; labels = []
for lab, a, b, c, m in pts:
    for k, (g, dx) in enumerate(((a, -0.13), (b, 0.13))):
        e = g['estimate_pct']; lo, hi = g['ci95_pct']
        ax.errorbar(x + dx, e, yerr=[[e - lo], [hi - e]], fmt=m, color=c, mfc=c if k == 0 else 'white', ms=4.5, capsize=2, lw=1)
    labels.append(lab); x += 1
names = {'A0': 'A0\nFP8 KV\nFlashInfer', 'A1': 'A1\nBF16 KV\nFlashAttn', 'A2': 'A2\nBF16 KV\nFlashAttn'}
for arm in ('A0', 'A1', 'A2'):
    for k, (r, dx) in enumerate((('A', -0.13), ('B', 0.13))):
        e, (lo, hi) = S6['arms'][arm][r]['restart_choice']
        ax.errorbar(x + dx, e, yerr=[[e - lo], [hi - e]], fmt='D', color=GREEN, mfc=GREEN if k == 0 else 'white', ms=4, capsize=2, lw=1)
    labels.append(names[arm]); x += 1
ax.set_xticks(range(x)); ax.set_xticklabels(labels, fontsize=6.8); ax.axvline(1.5, color=INK2, lw=0.6, ls=':')
ax.text(0.5, 24.6, 'Step 5', ha='center', fontsize=7, color=INK2); ax.text(3, 24.6, 'Step 6: NVFP4 weights', ha='center', fontsize=7, color=INK2)
ax.set_ylabel('Restart choice disagreement (%)'); ax.set_ylim(0, 26); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker='o', color=INK2, lw=0, label='Route A (filled)'),
                   Line2D([], [], marker='o', color=INK2, mfc='white', lw=0, label='Route B (open)')],
          frameon=False, loc='center left', bbox_to_anchor=(0, 0.55), fontsize=7)
save(fig, 'fig_controls')
