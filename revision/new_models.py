"""New baselines for the revision of CS-2026:10:151353, under the matched protocol of release 2.1.1:
stratified 80/20, seeds 0-4, vocab/embeddings fitted on train only, F1 positive class at 0.5.
Models: word-CNN (re-run, env check), char-CNN, TF-IDF unigram LogReg, fastText (skip-gram, trained on
train split) averaged embeddings + LogReg."""
import sys, time, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
REPO=Path(sys.argv[1]); OUT=sys.argv[2]; which=sys.argv[3].split(',')
D=REPO/'data/synth'
CATS=['granulated_sugar','milk','bread','beer','laundry_detergent','fresh_apples']
torch.set_num_threads(1)
MAXE,TOL,NIC=200,1e-4,10
def fit_loop(model,X,y,seed):
    opt=torch.optim.Adam(model.parameters(),lr=2e-3); lf=nn.BCEWithLogitsLoss(); best=np.inf; ni=0; ne=0
    for _ in range(MAXE):
        perm=torch.randperm(len(X)); tot=0;nb=0
        for i in range(0,len(X),128):
            idx=perm[i:i+128]; opt.zero_grad(); l=lf(model(X[idx]),y[idx]); l.backward(); opt.step(); tot+=float(l); nb+=1
        ne+=1; el=tot/nb; ni=ni+1 if el>best-TOL else 0; best=min(best,el)
        if ni>=NIC: break
    return ne
class WCNN(nn.Module):
    def __init__(s,v): super().__init__(); s.e=nn.Embedding(v,32,padding_idx=0); s.c=nn.Conv1d(32,64,3,padding=1); s.f=nn.Linear(64,1)
    def forward(s,x): h=torch.relu(s.c(s.e(x).transpose(1,2))); return s.f(h.max(2).values).squeeze(1)
class CCNN(nn.Module):
    # character-level CNN: char embedding 32, filters of width 3,4,5 (64 each), global max-pool, linear
    def __init__(s,v): super().__init__(); s.e=nn.Embedding(v,32,padding_idx=0); s.cs=nn.ModuleList([nn.Conv1d(32,64,k,padding=k//2) for k in (3,4,5)]); s.f=nn.Linear(192,1)
    def forward(s,x):
        e=s.e(x).transpose(1,2); return s.f(torch.cat([torch.relu(c(e)).max(2).values for c in s.cs],1)).squeeze(1)
def wenc(texts,stoi,L=12):
    o=np.zeros((len(texts),L),dtype=np.int64)
    for i,t in enumerate(texts):
        for j,w in enumerate(t.split()[:L]): o[i,j]=stoi.get(w,1)
    return torch.tensor(o)
def cenc(texts,stoi,L=64):
    o=np.zeros((len(texts),L),dtype=np.int64)
    for i,t in enumerate(texts):
        for j,ch in enumerate(t[:L]): o[i,j]=stoi.get(ch,1)
    return torch.tensor(o)
def run(kind,Xtr,ytr,Xte,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    if kind in('word_cnn','char_cnn'):
        if kind=='word_cnn':
            from collections import Counter
            c=Counter(w for t in Xtr for w in t.split()); itos=['<p>','<u>']+[w for w,_ in c.most_common(4000)]; stoi={w:i for i,w in enumerate(itos)}
            A=wenc(Xtr,stoi); B=wenc(Xte,stoi); m=WCNN(len(stoi))
        else:
            chars=sorted(set(''.join(Xtr))); stoi={c:i+2 for i,c in enumerate(chars)}
            A=cenc(Xtr,stoi); B=cenc(Xte,stoi); m=CCNN(len(stoi)+2)
        ne=fit_loop(m,A,torch.tensor(np.asarray(ytr),dtype=torch.float32),seed); m.eval()
        with torch.no_grad(): p=(torch.sigmoid(m(B))>0.5).long().numpy()
        return p,ne
    if kind=='tfidf':
        v=TfidfVectorizer(); A=v.fit_transform(Xtr); B=v.transform(Xte)
        return LogisticRegression(max_iter=1000,random_state=seed).fit(A,ytr).predict(B),None
    if kind=='fasttext':
        from gensim.models import FastText
        toks=[t.split() for t in Xtr]
        ft=FastText(sentences=toks,vector_size=100,window=5,min_count=1,sg=1,epochs=20,seed=seed,workers=1,min_n=3,max_n=5)
        def emb(T): return np.vstack([np.mean([ft.wv[w] for w in t.split()],0) if t.split() else np.zeros(100) for t in T])
        from sklearn.preprocessing import StandardScaler
        sc=StandardScaler().fit(emb(Xtr))  # embeddings standardised on train only
        return LogisticRegression(max_iter=1000,random_state=seed).fit(sc.transform(emb(Xtr)),ytr).predict(sc.transform(emb(Xte))),None
rows=[]
for c in CATS:
    df=pd.read_parquet(D/f'{c}.parquet'); t=df.text.tolist(); y=df.label.values
    for s in range(5):
        Xtr,Xte,ytr,yte=train_test_split(t,y,test_size=0.2,stratify=y,random_state=s)
        for k in which:
            t0=time.time(); p,ne=run(k,Xtr,ytr,Xte,s)
            rows.append(dict(category=c,seed=s,model=k,f1=f1_score(yte,p,zero_division=0),train_s=time.time()-t0,n_epochs=ne))
            print(c,s,k,round(rows[-1]['f1'],4),round(rows[-1]['train_s'],1),flush=True)
pd.DataFrame(rows).to_csv(OUT,index=False)
