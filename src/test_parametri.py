import sys, subprocess, os, glob, uuid, pandas as pd, matplotlib.pyplot as plt
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed

if len(sys.argv) < 6:
    print("Uso: python3 optimize.py <exe> <graph_dir> <mode> <puro|ibrido> <out_dir>")
    sys.exit(1)

exe, graph_dir, mode, algo, out_dir = sys.argv[1:6]
os.makedirs(out_dir, exist_ok=True)

defs = {'m': 0.00870, 'c': 0.79, 't': 4, 'e': 0.019}
is_ibrido = (algo.lower() == 'ibrido')
runs, P, G = (1, 200, 500) if is_ibrido else (10, 1000, 6000)

def run_cmd(graph, p, m, c, t, e, g):
    hf = os.path.join(out_dir, f"tmp_{uuid.uuid4().hex}.csv")
    cmd = [exe, graph, str(runs), str(p), str(m), str(c), str(t), str(e), str(g), hf]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if os.path.exists(hf):
        try: os.remove(hf)
        except OSError: pass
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
    plt.close()

def process_instance(graph):
    print(f"Istanza: {os.path.basename(graph)}")
    if mode == 'pop_gens':
        v1 = [100, 200, 300, 400, 500] if is_ibrido else [100, 200, 400, 600, 800, 1000]
        v2 = [50, 100, 250, 500, 750, 1000] if is_ibrido else [500, 1000, 2500, 5000, 7500, 10000]
        tasks = [({'graph': graph, 'p': x, 'm': defs['m'], 'c': defs['c'], 't': defs['t'], 'e': defs['e'], 'g': y}, x, y) for x, y in product(v1, v2)]
        p1, p2 = 'Pop', 'Gens'
    elif mode == 'mut_cross':
        v1, v2 = [0.001, 0.005, 0.01, 0.05, 0.1], [0.6, 0.7, 0.8, 0.9, 1.0]
        tasks = [({'graph': graph, 'p': P, 'm': x, 'c': y, 't': defs['t'], 'e': defs['e'], 'g': G}, x, y) for x, y in product(v1, v2)]
        p1, p2 = 'Mut', 'Cross'
    elif mode == 'tour_elit':
        v1, v2 = [2, 3, 4, 5, 8], [0.005, 0.01, 0.02, 0.05, 0.1]
        tasks = [({'graph': graph, 'p': P, 'm': defs['m'], 'c': defs['c'], 't': x, 'e': y, 'g': G}, x, y) for x, y in product(v1, v2)]
        p1, p2 = 'Tour', 'Elit'
    else: sys.exit(1)

    data = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(run_cmd, **kw): (x, y) for kw, x, y in tasks}
        for f in as_completed(futures):
            x, y = futures[f]
            data.append([x, y, *f.result()])
            
    df = pd.DataFrame(data, columns=[p1, p2, 'Best', 'Avg', 'Std', 'Time', 'ViolBest', 'ViolAvg'])
    df['Norm_Avg'] = (df['Avg'] - df['Avg'].min()) / (df['Avg'].max() - df['Avg'].min() + 1e-9)
    df['Norm_Time'] = (df['Time'] - df['Time'].min()) / (df['Time'].max() - df['Time'].min() + 1e-9)
    df['Score'] = df['Norm_Avg'] + df['Norm_Time']
    
    bname = os.path.basename(graph)
    df.to_csv(f"{out_dir}/{bname}_{mode}.csv", index=False)
    plot_3d(df, p1, p2, f"{out_dir}/{bname}_{mode}.png")
    
    best = df.loc[df['Score'].idxmin()].copy()
    best['Instance'] = bname
    return best

if __name__ == '__main__':
    graphs = glob.glob(os.path.join(graph_dir, "*.txt"))
    results = [process_instance(g) for g in graphs]
        
    summary = pd.DataFrame(results)
    cols = ['Instance'] + [c for c in summary.columns if c != 'Instance']
    summary.to_csv(f"{out_dir}/summary_{mode}.csv", index=False, columns=cols)