import glob
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

if len(sys.argv) < 2:
    sys.exit(1)
res_dir = sys.argv[1]
sns.set_theme(style="whitegrid")

modes = {
    'pop_gens': ['Pop', 'Gens'],
    'mut_cross': ['Mut', 'Cross'],
    'tour_elit': ['Tour', 'Elit'],
}
targets = {'Nodes': 'nodi', 'Edges': 'archi'}

for target, label in targets.items():
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, (mode, params) in enumerate(modes.items()):
        files = glob.glob(os.path.join(res_dir, f"summary_{mode}*.csv"))
        if not files:
            continue

        df = pd.read_csv(files[0])
        df[['Nodes', 'Edges']] = df['Instance'].str.extract(
            r'(\d+)_(\d+)'
        ).astype(int)

        for j, p in enumerate(params):
            ax = axes[i * 2 + j]
            sns.boxplot(
                x=target,
                y=p,
                data=df,
                ax=ax,
                color='whitesmoke',
                showfliers=False,
            )
            sns.stripplot(
                x=target,
                y=p,
                data=df,
                ax=ax,
                hue=target,
                palette='viridis',
                size=8,
                jitter=0.2,
                legend=False,
                alpha=0.8,
            )
            ax.set_title(
                f"Trend: Optimal {p} vs {target}",
                fontsize=12,
                fontweight='bold',
            )
            ax.set_xlabel(f"Number of {target}")
            ax.set_ylabel(p)

    plt.tight_layout()
    plt.savefig(
        os.path.join(res_dir, f"optimal_parameters_trend_{label}.png"), dpi=300
    )
    plt.show()