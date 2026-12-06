import sys,numpy as np,pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from gensim.models import FastText
D=Path(sys.argv[1])/'data/synth'
CATS=['granulated_sugar','milk','bread','beer','laundry_detergent','fresh_apples']
rows=[]
for c in CATS:
    df=pd.read_parquet(D/f'{c}.parquet'); t=df.text.tolist(); y=df.label.values
    for s in range(5):
        Xtr,Xte,ytr,yte=train_test_split(t,y,test_size=0.2,stratify=y,random_state=s)
        v=TfidfVectorizer(); A=v.fit_transform(Xtr)
        m=LogisticRegression(max_iter=1000,random_state=s).fit(A,ytr); rows.append(('tfidf',c,s,int(m.n_iter_[0])))
        ft=FastText(sentences=[x.split() for x in Xtr],vector_size=100,window=5,min_count=1,sg=1,epochs=20,seed=s,workers=1,min_n=3,max_n=5)
        E=np.vstack([np.mean([ft.wv[w] for w in x.split()],0) for x in Xtr]); sc=StandardScaler().fit(E)
        m=LogisticRegression(max_iter=1000,random_state=s).fit(sc.transform(E),ytr); rows.append(('fasttext',c,s,int(m.n_iter_[0])))
d=pd.DataFrame(rows,columns=['model','cat','seed','n_iter']); d.to_csv(sys.argv[2],index=False)
print(d.groupby('model').n_iter.describe())
