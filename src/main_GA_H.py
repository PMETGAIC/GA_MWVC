import os
import sys

print("--- DEBUG: Avvio script main_GA_H.py ---")

# 1. Controllo argomenti da riga di comando
if len(sys.argv) < 2:
    print("[ERRORE CRITICO] Mancano argomenti! Devi passare la cartella delle istanze.")
    print("Esempio: python3 src/main_GA_H.py data/wvcp-instances")
    sys.exit(1)

instances_dir = sys.argv[1]
print(f"[DEBUG] Cartella istanze specificata: '{instances_dir}'")

if not os.path.exists(instances_dir):
    print(f"[ERRORE CRITICO] La cartella '{instances_dir}' NON esiste!")
    sys.exit(1)

# 2. Controllo importazione parametri
try:
    print("[DEBUG] Tentativo di importazione di PARAMETRI_PER_ISTANZA...")
    from GA_HYBRID.parametri_istanze import PARAMETRI_PER_ISTANZA
    print(f"[DEBUG] Importazione riuscita! Trovate {len(PARAMETRI_PER_ISTANZA)} configurazioni.")
except Exception as e:
    print(f"[ERRORE CRITICO] Fallita importazione dei parametri: {e}")
    sys.exit(1)

# 3. Controllo file C++ e compilazione
base_dir = os.path.dirname(os.path.abspath(__file__))
exec_path = os.path.join(base_dir, "GA_HYBRID/GA_H")
cpp_path = os.path.join(base_dir, "GA_HYBRID/GA_H.cpp")

print(f"[DEBUG] Percorso eseguibile: '{exec_path}'")
if not os.path.exists(exec_path) or os.path.getsize(exec_path) == 0:
    print("[WARN] Eseguibile GA_H assente o vuoto. Avvio compilazione con g++...")
    if not os.path.exists(cpp_path):
        print(f"[ERRORE CRITICO] File sorgente C++ non trovato in '{cpp_path}'!")
        sys.exit(1)
    ret_comp = os.system(f"g++ -O3 {cpp_path} -o {exec_path}")
    if ret_comp != 0:
        print("[ERRORE CRITICO] Compilazione C++ fallita!")
        sys.exit(1)
    print("[DEBUG] Compilazione completata con successo.")
else:
    print("[DEBUG] Eseguibile GA_H presente e pronto.")

# 4. Preparazione cartelle di output
out_dir = "results/GA_HYBRID"
os.makedirs(out_dir, exist_ok=True)
out_txt = "risultati_GA_HYBRID.txt"
open(out_txt, "w").close()
print(f"[DEBUG] File di log creato/pulito: '{out_txt}'")
print("-" * 50)

# 5. Ciclo principale di esecuzione
istanze_processate = 0
istanze_saltate = 0

for i, c in enumerate(PARAMETRI_PER_ISTANZA, 1):
    nome_file = c.get("name_file", "SCONOSCIUTO")
    inst_path = os.path.join(instances_dir, nome_file)
    
    print(f"[DEBUG {i}/{len(PARAMETRI_PER_ISTANZA)}] Verifica istanza: '{nome_file}' ... ", end="")
    
    if not os.path.exists(inst_path):
        print(f"FALLITA! File '{inst_path}' non trovato. Salto.")
        istanze_saltate += 1
        continue
    
    print("OK! Avvio GA_H...")
    istanze_processate += 1
    
    csv_out = f"{out_dir}/{nome_file}_hist.csv"
    cmd = f"{exec_path} {inst_path} {c['Pop']} {c['Mut']} {c['Cross']} {c['Tour']} {c['Elit']} {c['Gens']} 100 {csv_out}"
    
    print(f"  -> Comando: {cmd}")
    os.system(f"printf '{nome_file} -> ' >> {out_txt}")
    ret_run = os.system(f"{cmd} >> {out_txt}")
    
    if ret_run != 0:
        print(f"  [ATTENZIONE] Il comando ha restituito codice di errore {ret_run}!")
        os.system(f"echo ' [ERRORE RUN {ret_run}]' >> {out_txt}")

print("-" * 50)
print(f"--- RIEPILOGO FINALE ---")
print(f"Istanze eseguite con successo: {istanze_processate}")
print(f"Istanze saltate (file non trovato): {istanze_saltate}")
print(f"Controlla il file '{out_txt}' per i risultati.")