import os, glob
import pandas as pd
import matplotlib.pyplot as plt

#log_dir = "src/GA_HYBRID/results"
log_dir = "src/GA_PURO/results"

for csv_file in glob.glob(os.path.join(log_dir, "*.csv")):
    df = pd.read_csv(csv_file)
    if not {'Gen', 'BestFitness', 'StdDev'}.issubset(df.columns):
        continue
    
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    
    # Curva della Best Fitness (asse sinistro)
    color1 = 'tab:blue'
    ax1.set_xlabel('Generazioni')
    ax1.set_ylabel('Best Fitness (Peso)', color=color1, fontweight='bold')
    l1 = ax1.plot(df['Gen'], df['BestFitness'], color=color1, lw=2, label='Best Fitness')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # Curva della Deviazione Standard (asse destro)
    ax2 = ax1.twinx()  
    color2 = 'tab:orange'
    ax2.set_ylabel('Deviazione Standard (StdDev)', color=color2, fontweight='bold')
    l2 = ax2.plot(df['Gen'], df['StdDev'], color=color2, lw=1.5, linestyle='--', label='StdDev')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    # Legenda unificata
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc='upper right')
    
    # Salvataggio
    png_path = os.path.splitext(csv_file)[0] + ".png"
    plt.title(f"Analisi Convergenza: {os.path.basename(csv_file)}")
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()
    print(f"Generato: {png_path}")