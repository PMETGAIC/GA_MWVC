import sys, subprocess, pandas as pd, matplotlib.pyplot as plt
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed

if len(sys.argv) < 4:
    sys.exit(1)

exe, graph, out_pref = sys.argv[1:4]
runs, B_MUT, B_CROSS, B_TOUR, B_ELIT = 10, 0.00870, 0.79, 4, 0.019

def run_cmd(p, g):
    res = subprocess.run(
        [exe, graph, str(runs), str(p), str(B_MUT), str(B_CROSS), str(B_TOUR), str(B_ELIT), str(g)],
        capture_output=True, text=True
    )
    stats = next((l.split(':')[1] for l in res.stdout.split('\n') if l.startswith('STATS:')), None)
    return [*map(float, stats.split(','))] if stats else [0]*6

def plot_3d(df, x, y, fname):
    fig = plt.figure(figsize=(15, 5))
    for i, col in enumerate(['Best', 'Avg', 'Time'], 1):
        ax = fig.add_subplot(1, 3, i, projection='3d')
        ax.plot_trisurf(df[x], df[y], df[col], cmap='viridis')
        ax.set_title(col); ax.set_xlabel(x); ax.set_ylabel(y); ax.set_zlabel(col)
    plt.tight_layout()
    plt.savefig(fname)

if __name__ == '__main__':
    tasks = list(product([100, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000], [500, 1000, 2500, 5000, 6000, 7000, 8000, 9000, 10000, 12500, 15000]))
    data = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(run_cmd, p, g): (p, g) for p, g in tasks}
        for f in as_completed(futures):
            p, g = futures[f]
            data.append([p, g, *f.result()])
            
    df = pd.DataFrame(data, columns=['Pop', 'Gens', 'Best', 'Avg', 'Std', 'Time', 'ViolBest', 'ViolAvg'])
    df.to_csv(f"{out_pref}_pop_gens.csv", index=False)
    plot_3d(df, 'Pop', 'Gens', f"{out_pref}_pop_gens.png")
    plt.show()