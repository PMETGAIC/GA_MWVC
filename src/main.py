import os, subprocess, sys
from GA_PURO.parametri_istanze import PARAMETRI_PER_ISTANZA

instances_dir, choice = sys.argv[1], sys.argv[2]
runs = "100" 

out_folder = "results/GA_HYBRID" if choice == "ibrido" else "results/GA_PURO"
exec_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GA_HYBRID/GA_H" if choice == "ibrido" else "GA_PURO/GA_params")

os.makedirs(out_folder, exist_ok=True)

with open("risultati.txt", "w") as f:
    for cfg in PARAMETRI_PER_ISTANZA:
        inst = os.path.join(instances_dir, cfg['name_file'])
        if not os.path.exists(inst): continue

        # ORDINE CORRETTO: exec, inst, runs, pop, mut, cross, tour, elit, gens, csv
        cmd = [
            exec_path, inst, runs, 
            str(cfg['Pop']), str(cfg['Mut']), str(cfg['Cross']),
            str(cfg['Tour']), str(cfg['Elit']), str(cfg['Gens']),
            os.path.join(out_folder, f"{cfg['name_file']}_hist.csv")
        ]

        print(f"\n--- Esecuzione: {cfg['name_file']} ---")
        print(f"Comando eseguito: {' '.join(cmd)}")
        
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
            last_line = ""
            for line in p.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                if line.startswith("STATS:"): last_line = line.strip()
            
            if last_line:
                f.write(f"{cfg['name_file']} -> {last_line}\n")
                f.flush()