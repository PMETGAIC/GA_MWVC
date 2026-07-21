import sys
import subprocess
import optuna

if len(sys.argv) < 3:
    print("Usage: python tune_optuna.py <exe> <graph> [n_trials]")
    sys.exit(1)

exe, graph = sys.argv[1:3]
n_trials = int(sys.argv[3]) if len(sys.argv) > 3 else 50
gens, runs = 1000, 10

def objective(trial):
    p = trial.suggest_int("pop", 200, 10000, step=25)
    m = trial.suggest_float("mut", 0.0005, 0.05, log=True)
    c = trial.suggest_float("cross", 0.75, 1.0)
    t = trial.suggest_int("tour", 2, 6)
    e = trial.suggest_float("elit", 0.0, 0.05)
    
    print(f"Trial {trial.number} -> Pop:{p} Mut:{m:.5f} Cross:{c:.2f} Tour:{t} Elit:{e:.3f}")
    
    res = subprocess.run(
        [exe, graph, str(runs), str(p), str(m), str(c), str(t), str(e), str(gens)],
        capture_output=True, text=True
    )
    
    if res.returncode != 0:
        raise optuna.exceptions.TrialPruned()
    
    stats_line = next((l for l in res.stdout.split('\n') if l.startswith('STATS:')), None)
    if not stats_line:
        raise optuna.exceptions.TrialPruned()
        
    try:
        stats = [float(x.strip()) for x in stats_line.split(':')[1].replace(' sec ', '').split(',')]
        best_w, avg_time, best_v = stats[0], stats[3], stats[4]
        
        if best_w <= 0 or avg_time <= 0:
            raise optuna.exceptions.TrialPruned()
            
    except (IndexError, ValueError):
        raise optuna.exceptions.TrialPruned()
        
    return best_v, best_w, avg_time

if __name__ == '__main__':
    study = optuna.create_study(directions=["minimize", "minimize", "minimize"])
    study.optimize(objective, n_trials=n_trials)

    print("\n--- MIGLIORI PARAMETRI SOTTO SOGLIA ---")
    valid_trials = [t for t in study.best_trials if t.values and t.values[0] == 0]
    for i, t in enumerate(valid_trials):
        print(f"\nSolution {i+1}:")
        print(f"  Values (Violations, Weight, Time): {t.values}")
        print(f"  Params: {t.params}")