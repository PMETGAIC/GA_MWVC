import os
import subprocess
import sys
from GA_PURO.parametri_istanze import PARAMETRI_PER_ISTANZA

instances_dir = sys.argv[1]
exec_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "GA_PURO/GA_params"
)

with open("risultati.txt", "w") as f:
    for config in PARAMETRI_PER_ISTANZA:
        inst_path = os.path.join(instances_dir, config['name_file'])
        if not os.path.exists(inst_path):
            continue

        cmd = [
            exec_path,
            inst_path,
            "100",
            str(config['Pop']),
            str(config['Mut']),
            str(config['Cross']),
            str(config['Tour']),
            str(config['Elit']),
            str(config['Gens']),
            f"results/GA_PURO/{config['name_file']}_hist.csv",
        ]

        print(f"Esecuzione: {config['name_file']} ...")
        res = subprocess.run(cmd, capture_output=True, text=True)
        f.write(f"{config['name_file']} -> {res.stdout.strip()}\n")
        f.flush()