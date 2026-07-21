import sys
import pandas as pd
import matplotlib.pyplot as plt

def main():
    files = sys.argv[1:] if len(sys.argv) > 1 else ['history.csv']
    plt.figure(figsize=(12, 6))
    
    for f in files:
        df = pd.read_csv(f)
        label = f if len(files) > 1 else 'Best Fitness'
        plt.plot(df['Gen'], df['BestFitness'], label=label, linewidth=2)
        if 'StdDev' in df.columns:
            plt.fill_between(df['Gen'], df['BestFitness'] - df['StdDev'], df['BestFitness'] + df['StdDev'], alpha=0.15)
            
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.title('Convergence Analysis')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()