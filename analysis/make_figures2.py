"""Additional figures from extended.json."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = json.load(open(sys.argv[1])); OUT = sys.argv[2]
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
COL = {'BF16': BLUE, 'NVFP4': ORANGE}; MK = {'BF16': 'o', 'NVFP4': 's'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})


def save(fig, name):
    fig.tight_layout(); fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)


# per-process accuracy strip plot
fig, ax = plt.subplots(figsize=(3.5, 2.6))
cells = [('step4', 'A', 'Step 4 A'), ('step5', 'A', 'Step 5 A'), ('step5', 'B', 'Step 5 B')]
rng = np.random.default_rng(1)
for j, (b, r, lab) in enumerate(cells):
    for k, arm in enumerate(('BF16', 'NVFP4')):
        acc = np.array(R[b][arm][r]['per_process_accuracy_pct'])
        x = j + (k - 0.5) * 0.36 + rng.uniform(-0.07, 0.07, len(acc))
        ax.scatter(x, acc, s=10, marker=MK[arm], color=COL[arm], edgecolor='white', linewidth=0.4,
                   label=arm if j == 0 else None, zorder=3)
        ax.hlines(acc.mean(), j + (k - 0.5) * 0.36 - 0.13, j + (k - 0.5) * 0.36 + 0.13, color=INK, lw=1.0, zorder=4)
ax.set_xticks(range(3)); ax.set_xticklabels([c[2] for c in cells])
ax.set_ylabel('Per-process accuracy (%)'); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.62))
save(fig, 'fig_accuracy')

# step4 vs step5 per-item disagreement (NVFP4 A)
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for arm in ('BF16', 'NVFP4'):
    d4 = 100 * np.array(R['step4'][arm]['A']['_item_disagreement']); d5 = 100 * np.array(R['step5'][arm]['A']['_item_disagreement'])
    d4 = d4 + rng.uniform(-0.8, 0.8, len(d4)); d5 = d5 + rng.uniform(-0.8, 0.8, len(d5))
    ax.scatter(d4, d5, s=6, marker=MK[arm], color=COL[arm], alpha=0.55, edgecolor='none', label=arm)
ax.plot([0, 90], [0, 90], color=INK2, lw=0.8, ls='--')
ax.set_xlabel('Step 4 per-item restart disagreement (%)'); ax.set_ylabel('Step 5 per-item restart disagreement (%)')
ax.set_xlim(-2, 92); ax.set_ylim(-2, 92); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.text(2, 85, f"NVFP4 r = {R['step4_vs_step5_item_disagreement_pearson_NVFP4']:.2f}\nBF16 r = {R['step4_vs_step5_item_disagreement_pearson_BF16']:.2f}", fontsize=7, color=INK, va='top')
ax.legend(frameon=False, loc='lower right')
save(fig, 'fig_item_stability')

# category bars (Step 5 route A)
cats = sorted(R['step5']['BF16']['A']['by_category'], key=lambda c: R['step5']['NVFP4']['A']['by_category'][c]['restart_choice_pct'])
fig, ax = plt.subplots(figsize=(3.5, 3.4))
y = np.arange(len(cats)); h = 0.38
for k, arm in enumerate(('BF16', 'NVFP4')):
    v = [R['step5'][arm]['A']['by_category'][c]['restart_choice_pct'] for c in cats]
    ax.barh(y + (k - 0.5) * h, v, height=h - 0.04, color=COL[arm], label=arm, edgecolor='white', linewidth=0.6,
            hatch=None if arm == 'BF16' else '////')
ax.set_yticks(y); ax.set_yticklabels([f"{c} ({R['step5']['BF16']['A']['by_category'][c]['n']})" for c in cats], fontsize=6.5)
ax.set_xlabel('Restart choice disagreement (%)'); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='lower right')
save(fig, 'fig_category')

# within-process by order
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
for ax, arm in zip(axes, ('BF16', 'NVFP4')):
    rows = R['step5_per_process'][arm]
    for j, (route, key) in enumerate((('A', 'within_A_pct'), ('B', 'within_B_pct'))):
        for k, order in enumerate(('ABBA', 'BAAB')):
            v = [r[key] for r in rows if r['order'] == order]
            x = j * 1.0 + (k - 0.5) * 0.36 + rng.uniform(-0.06, 0.06, len(v))
            ax.scatter(x, v, s=12, marker='o' if order == 'ABBA' else '^', color=COL[arm],
                       alpha=1.0 if order == 'ABBA' else 0.55, edgecolor='white', linewidth=0.4,
                       label=order if j == 0 else None)
            ax.hlines(np.mean(v), j + (k - 0.5) * 0.36 - 0.12, j + (k - 0.5) * 0.36 + 0.12, color=INK, lw=1.0)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Route A', 'Route B']); ax.set_title(arm, fontsize=8.5)
    ax.set_ylabel('Within-process choice\ndisagreement (%)'); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=7)
save(fig, 'fig_order')

# ECDF of modal option log-prob SD
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for arm in ('BF16', 'NVFP4'):
    sd = np.sort(np.array(R['step5'][arm]['A']['_sd']))
    ax.step(sd, np.arange(1, len(sd) + 1) / len(sd), where='post', color=COL[arm], lw=1.6,
            ls='-' if arm == 'BF16' else '--', label=arm)
ax.set_xlabel('Across-process SD of modal-option score (nats)')
ax.set_ylabel('Cumulative share of questions'); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='lower right')
save(fig, 'fig_sd')
