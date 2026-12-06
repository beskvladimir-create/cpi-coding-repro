# Per-item test predictions of the character CNN and word CNN (model code from new_models.py), for the hard-subset table.
import sys, numpy as np, pandas as pd
import pathlib
HERE=pathlib.Path(__file__).resolve().parent; REPO=str(HERE.parent)
src=open(HERE/'new_models.py').read().split('rows=[]')[0]
src=src.replace("REPO=Path(sys.argv[1]); OUT=sys.argv[2]; which=sys.argv[3].split(',')","REPO=Path(%r)"%REPO)
g={'__name__':'nm'}; exec(src,g)
sys.path.insert(0,REPO+'/src')
from make_synth import _categories
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
recs=[]; f1s=[]
for cfg in _categories():
    df=pd.read_parquet(f'{REPO}/data/synth/{cfg.name}.parquet'); t=df.text.tolist(); y=df.label.values
    key=set(w for p in cfg.key_phrases for w in p)
    for s in range(5):
        Xtr,Xte,ytr,yte=train_test_split(t,y,test_size=0.2,stratify=y,random_state=s)
        P={}
        for k in ['char_cnn','word_cnn']:
            P[k],ne=g['run'](k,Xtr,ytr,Xte,s); f1s.append(dict(category=cfg.name,seed=s,model=k,f1=f1_score(yte,P[k]),ne=ne))
        for i,x in enumerate(Xte):
            toks=set(x.lower().split()); has=bool(key&toks)
            recs.append(dict(category=cfg.name,seed=s,i=i,y=yte[i],has=has,text=x,**{m:P[m][i] for m in P}))
        print(cfg.name,s,f1s[-2]['f1'],f1s[-1]['f1'],flush=True)
pd.DataFrame(recs).to_csv('hard_cnn_items.csv',index=False); pd.DataFrame(f1s).to_csv('hard_cnn_f1.csv',index=False)
