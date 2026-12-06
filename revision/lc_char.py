import sys, numpy as np, pandas as pd, pathlib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
D=pathlib.Path(sys.argv[1])/'data/synth'
cats=['granulated_sugar','milk','bread','beer','laundry_detergent','fresh_apples']
vecs={'bow':lambda:CountVectorizer(binary=True),'char3-5':lambda:CountVectorizer(binary=True,analyzer='char_wb',ngram_range=(3,5))}
rows=[]
for c in cats:
    df=pd.read_parquet(D/f'{c}.parquet'); t=df.text.tolist(); y=df.label.values
    for frac in [0.05,0.10,0.20,0.40,1.0]:
        for kind in vecs:
            f=[];n=[]
            for s in range(5):
                Xtr,Xte,ytr,yte=train_test_split(t,y,test_size=0.2,stratify=y,random_state=s)
                if frac<1: Xs,_,ys,_=train_test_split(Xtr,ytr,train_size=frac,stratify=ytr,random_state=s)
                else: Xs,ys=Xtr,ytr
                v=vecs[kind](); A=v.fit_transform(Xs); B=v.transform(Xte)
                m=LogisticRegression(max_iter=1000,random_state=s).fit(A,ys)
                f.append(f1_score(yte,m.predict(B),zero_division=0)); n.append(len(Xs))
            rows.append(dict(category=c,model=kind,train_fraction=frac,n_train_examples=int(np.mean(n)),f1_mean=np.mean(f),f1_sd=np.std(f)))
r=pd.DataFrame(rows); r.to_csv(sys.argv[2],index=False)
