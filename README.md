# GA_MWVC

# per scaricate i requirement (fai il VE)
``` bash
python3 -m venv .venv
source .venv/bin/activate

pip3 install -r requirement.txt
```

# per eseguire test su tutte le istanze 
``` bash
python3 ./src/main.py
```
# per eseguire test su una sola istanza 
``` bash
python3 ./src/main.py ./vc_XXX_YYYY.txt
```
# per eseguire un plot
``` bash
python3 ./src/main.py ./result/log_vc_XXX_YYYY.csv
```
