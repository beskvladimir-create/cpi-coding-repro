"""Serialized size and parameter count of the character CNN (untrained weights have the same size), per category and seed.
Usage: python revision/charcnn_size.py <repo root> <out.csv>"""
import sys, io, pickle, pathlib, numpy as np, pandas as pd, torch
HERE=pathlib.Path(__file__).resolve().parent
src=open(HERE/'new_models.py').read().split('rows=[]')[0].replace("REPO=Path(sys.argv[1]); OUT=sys.argv[2]; which=sys.argv[3].split(',')","REPO=Path(%r)"%sys.argv[1])
g={'__name__':'nm'}; exec(src,g)
rows=[]
for c in g['CATS']:
    df=pd.read_parquet(g['D']/f'{c}.parquet'); t=df.text.tolist(); y=df.label.values
    for s in range(5):
        Xtr,_,_,_=g['train_test_split'](t,y,test_size=0.2,stratify=y,random_state=s)
        stoi={ch:i+2 for i,ch in enumerate(sorted(set(''.join(Xtr))))}; m=g['CCNN'](len(stoi)+2)
        b=io.BytesIO(); torch.save(m.state_dict(),b); size=len(b.getvalue())+len(pickle.dumps(stoi))
        rows.append(dict(category=c,seed=s,params=sum(p.numel() for p in m.parameters()),size_kib=size/1024))
d=pd.DataFrame(rows); d.to_csv(sys.argv[2],index=False); print(d[['params','size_kib']].mean())
