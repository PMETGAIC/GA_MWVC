# GA_MWVC

## Setup
Configurazione del Virtual Environment e installazione delle dipendenze:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirement.txt
```

## Esecuzione
```bash
# per eseguire l'ibrido
python3 ./src/main.py ./data/wvcp-instances ibrido X


# per eseguire l'ibrido
python3 ./src/main.py ./data/wvcp-instances puro X
```

questo comando esegue tutte le istanze dentro 'data' X volte  
