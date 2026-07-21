import sys, subprocess, os, statistics
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXE = PROJECT_ROOT / "src" / "main"
DATA_DIR = PROJECT_ROOT / "data" / "wvcp-instances"

def get_params(file_path):
    try:
        with open(file_path) as f:
            n = len(set(x for l in (line.split() for line in f if line.strip() and not line.startswith(('#', '%'))) for x in l[:2]))
        return ["50", "0.02", "0.8", "3", "0.1", "800" if n >= 200 else "400", "30"]
    except:
        return ["100", "0.02", "0.8", "3", "0.1", "500", "30"]

def run_single(file_path):
    cmd = [str(EXE), str(file_path)] + get_params(file_path)
    try:
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        fits, times = [], []
        for line in res.stdout.splitlines():
            if "Fitness:" in line and "Time:" in line:
                parts = line.split('|')
                times.append(float(parts[1].split(':')[1].replace('s', '').strip()))
                fits.append(float(parts[2].split(':')[1].strip()))
        if fits:
            best = min(fits)
            avg = statistics.mean(fits)
            std = statistics.stdev(fits) if len(fits) > 1 else 0.0
            avg_t = statistics.mean(times)
            return f"[{file_path.name:<15}] Best: {best:.0f} | Avg: {avg:.2f} | Std: {std:.2f} | AvgTime: {avg_t:.4f}s"
        return f"[{file_path.name}] No valid output.\n{res.stdout}"
    except subprocess.CalledProcessError as e:
        return f"Error {file_path.name}: {e}"

def run_parallel(files):
    if not EXE.exists() or not files:
        return print("Missing executable or data files.")
    workers = min(len(files), os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed({ex.submit(run_single, f): f for f in files}):
            print(f.result())

if __name__ == "__main__":
    files = [DATA_DIR / f for f in sys.argv[1:] if (DATA_DIR / f).exists()] if len(sys.argv) > 1 else list(DATA_DIR.glob("*.txt"))
    run_parallel(files)