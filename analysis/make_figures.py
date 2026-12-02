"""Figures for the SM120 manuscript from recomputed.json and extra.json."""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

U = json.load(open(sys.argv[1])); X = json.load(open(sys.argv[2])); OUT = sys.argv[3]
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
COL = {'BF16': BLUE, 'NVFP4': ORANGE}; MK = {'BF16': 'o', 'NVFP4': 's'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})

# Fig 2: restart disagreement with process-level 95% intervals
cells = [('step4', 'A', 'Step 4\nRoute A'), ('step5', 'A', 'Step 5\nRoute A'), ('step5', 'B', 'Step 5\nRoute B')]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for ax, key, title in zip(axes, ('restart_choice', 'restart_correctness'),
                          ('(a) Restart choice disagreement', '(b) Restart correctness disagreement')):
    for j, (blk, rt, lab) in enumerate(cells):
        for k, arm in enumerate(('BF16', 'NVFP4')):
            g = U[blk]['groups'][f'{arm}_{rt}'][key]
            x = j + (k - 0.5) * 0.28
            e, (lo, hi) = g['estimate_pct'], g['ci95_pct']
            ax.errorbar(x, e, yerr=[[e - lo], [hi - e]], fmt=MK[arm], color=COL[arm], ms=5,
                        capsize=2.5, lw=1.2, label=arm if j == 0 else None)
            ax.annotate(f'{e:.2f}', (x, hi), xytext=(0, 3), textcoords='offset points',
                        ha='center', fontsize=6.5, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([c[2] for c in cells])
    ax.set_ylabel('Pair-item disagreement (%)'); ax.set_title(title, fontsize=8.5, color=INK)
    ax.set_ylim(0, None); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlim(-0.5, 2.5)
axes[0].legend(frameon=False, loc='center left', bbox_to_anchor=(0.02, 0.55))
fig.tight_layout(); fig.savefig(f'{OUT}/fig_restart.pdf'); fig.savefig(f'{OUT}/fig_restart.png', dpi=200)

# Fig 3: restart disagreement by item margin (Step 5 Route A)
fig, ax = plt.subplots(figsize=(3.5, 2.6))
bins = X['step5']['BF16']['A']['restart_choice_by_median_margin_bin']
labels = [f"[{b['lo']:g}, {b['hi']:g})" if b['hi'] is not None else f"≥{b['lo']:g}" for b in bins]
w = 0.38
for k, arm in enumerate(('BF16', 'NVFP4')):
    bb = X['step5'][arm]['A']['restart_choice_by_median_margin_bin']
    xs = [i + (k - 0.5) * w for i in range(len(bb))]
    ys = [b['restart_choice_pct'] for b in bb]
    ax.bar(xs, ys, width=w - 0.04, color=COL[arm], label=arm, edgecolor='white', linewidth=0.8,
           hatch=None if arm == 'BF16' else '////')
    for x, y, b in zip(xs, ys, bb):
        ax.annotate(f"n={b['n_items']}", (x, y), xytext=(0, 2), textcoords='offset points',
                    ha='center', fontsize=5.2, color=INK2, rotation=90)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=6.5)
ax.set_xlabel('Median top-1 minus top-2 option margin (nats)')
ax.set_ylabel('Restart choice disagreement (%)'); ax.set_ylim(0, 80)
ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_margin.pdf'); fig.savefig(f'{OUT}/fig_margin.png', dpi=200)

# Fig 4: endpoint separation (Step 5 Route A)
fig, ax = plt.subplots(figsize=(3.5, 2.3))
ends = [('Option-score\nchoice', lambda a: U['step5']['groups'][f'{a}_A']['restart_choice']['estimate_pct']),
        ('Correctness', lambda a: U['step5']['groups'][f'{a}_A']['restart_correctness']['estimate_pct']),
        ('Unrestricted\ngreedy token', lambda a: 100 * X['step5'][a]['A_greedy_token_restart']['count'] / X['step5'][a]['A_greedy_token_restart']['denominator'])]
for k, arm in enumerate(('BF16', 'NVFP4')):
    xs = [i + (k - 0.5) * w for i in range(3)]
    ys = [f(arm) for _, f in ends]
    ax.bar(xs, ys, width=w - 0.04, color=COL[arm], label=arm, edgecolor='white', linewidth=0.8,
           hatch=None if arm == 'BF16' else '////')
    for i, (x, y) in enumerate(zip(xs, ys)):
        ax.annotate(f'{y:.3f}' if i == 2 else f'{y:.2f}', (x, y), xytext=(0, 2), textcoords='offset points',
                    ha='center', fontsize=6.3, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([e[0] for e in ends])
ax.set_ylabel('Restart disagreement (%)'); ax.set_ylim(0, 23)
ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_endpoints.pdf'); fig.savefig(f'{OUT}/fig_endpoints.png', dpi=200)
