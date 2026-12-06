"""Cost of the character CNN under the protocol of Appendix D, with the unigram LR, char LR and word CNN
re-timed in the same session: 30 (category, seed) cells, one thread, warm-up first, fit = one wall-clock
fit from raw strings, inference = fastest of three passes over the test split incl. feature extraction."""
import sys,time,numpy as np,pandas as pd,torch
from threadpoolctl import threadpool_limits
sys.argv=[sys.argv[0],sys.argv[1],'x','char_cnn']
import pathlib; exec(open(pathlib.Path(__file__).resolve().parent/'new_models.py').read().split('rows=[]')[0])
from sklearn.feature_extraction.text import CountVectorizer
from collections import Counter
torch.set_num_threads(1); torch.set_num_interop_threads(1)
def fit_predict(kind,Xtr,ytr,Xte,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    t0=time.perf_counter()
    if kind in('unigram','char'):
        v=CountVectorizer(binary=True) if kind=='unigram' else CountVectorizer(binary=True,analyzer='char_wb',ngram_range=(3,5))
        m=LogisticRegression(max_iter=1000,random_state=seed).fit(v.fit_transform(Xtr),ytr); fit=time.perf_counter()-t0
        f=lambda X: m.predict(v.transform(X))
    else:
        if kind=='word_cnn':
            c=Counter(w for t in Xtr for w in t.split()); stoi={w:i for i,w in enumerate(['<p>','<u>']+[w for w,_ in c.most_common(4000)])}
            enc=lambda X: wenc(X,stoi); m=WCNN(len(stoi))
        else:
            stoi={ch:i+2 for i,ch in enumerate(sorted(set(''.join(Xtr))))}; enc=lambda X: cenc(X,stoi); m=CCNN(len(stoi)+2)
        fit_loop(m,enc(Xtr),torch.tensor(np.asarray(ytr),dtype=torch.float32),seed); fit=time.perf_counter()-t0; m.eval()
        def f(X):
            with torch.no_grad(): return (torch.sigmoid(m(enc(X)))>0.5).long().numpy()
    best=9e9
    for _ in range(3): t0=time.perf_counter(); f(Xte); best=min(best,time.perf_counter()-t0)
    return fit,len(Xte)/best
rows=[]
with threadpool_limits(1):
    w=['warm up token %d alpha beta'%i for i in range(64)]; wy=np.array([0,1]*32)
    for k in ['unigram','char','word_cnn','char_cnn']: fit_predict(k,w,wy,w,0)   # warm-up
    for c in CATS:
        df=pd.read_parquet(D/f'{c}.parquet'); t=df.text.tolist(); y=df.label.values
        for s in range(5):
            Xtr,Xte,ytr,yte=train_test_split(t,y,test_size=0.2,stratify=y,random_state=s)
            for k in ['unigram','char','word_cnn','char_cnn']:
                fit,ips=fit_predict(k,Xtr,ytr,Xte,s); rows.append(dict(category=c,seed=s,model=k,fit_s=fit,items_per_s=ips))
R=pd.DataFrame(rows); R.to_csv('cost_protocolD.csv',index=False)
S_=R.groupby('model')[['fit_s','items_per_s']].median(); print(S_)
u=S_.loc['unigram']; ch=S_.loc['char']
for m in S_.index: print(m,'fit x unigram',round(S_.loc[m,'fit_s']/u.fit_s,1),'fit x char',round(S_.loc[m,'fit_s']/ch.fit_s,1),'thru char/m',round(ch.items_per_s/S_.loc[m,'items_per_s'],2),'thru unigram/m',round(u.items_per_s/S_.loc[m,'items_per_s'],2))
