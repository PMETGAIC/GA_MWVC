import sys
import subprocess
import csv
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXE = PROJECT_ROOT / "src" / "main" 
DATA_DIR = PROJECT_ROOT / "data" / "wvcp-instances"
LOG_DIR = PROJECT_ROOT / "results"

PARAMS = ["50", "0.3", "100", "1"]

def run_single(file_path):
    LOG_DIR.mkdir(exist_ok=True)
    dest_log = LOG_DIR / f"log_{file_path.stem}.csv"
    cmd = [str(EXE), str(file_path)] + PARAMS + [str(dest_log)]
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        return f"Completato: {file_path.name}"
    except subprocess.CalledProcessError as e:
        return f"Errore {file_path.name}: {e}"

def run_specific(filename):
    file_path = DATA_DIR / filename
    if file_path.exists():
        print(run_single(file_path))
    else:
        print(f"File non trovato: {file_path}")

def run_all_parallel(max_workers=4):
    files = list(DATA_DIR.glob("*.txt"))
    if not EXE.exists() or not files:
        print("Eseguibile o file mancanti.")
        return

    print(f"Avvio {len(files)} test in parallelo...")
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_single, f): f for f in files}
        for future in as_completed(futures):
            print(future.result())

def plot_result(filename):
    stem = Path(filename).stem
    csv_path = LOG_DIR / f"{stem}.csv"
    
    if not csv_path.exists():
        print(f"File log non trovato: {csv_path}")
        return

    x, y, std = [], [], []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        next(reader, None)  # Salta l'header (Gen,BestFitness,StdDev)
        for row in reader:
            if len(row) == 3:
                x.append(int(row[0]))
                y.append(float(row[1]))
                std.append(float(row[2]))

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.set_xlabel("Generazione")
    ax1.set_ylabel("Best Fitness", color="b")
    ax1.plot(x, y, color="b", label="Best Fitness")
    ax1.tick_params(axis="y", labelcolor="b")
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.set_ylabel("StdDev", color="r")
    ax2.plot(x, std, color="r", linestyle="--", label="StdDev")
    ax2.tick_params(axis="y", labelcolor="r")

    plt.title(f"Convergenza e Diversità: {stem}")
    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--plot":
        plot_result(sys.argv[2])
    elif len(sys.argv) > 1:
        run_specific(sys.argv[1])
    else:
        run_all_parallel()