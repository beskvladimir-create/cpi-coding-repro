# Robustness of the character CNN: initialisation seed +100 and a 128-character window.
# Usage: python charcnn_robust.py <cats,comma-separated> <variants,comma-separated> <out.csv>
import sys, numpy as np, pandas as pd, torch, torch.nn as nn, time
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(1)
import pathlib; D=str(pathlib.Path(__file__).resolve().parents[1]/'data'/'synth')+'/'
class Net(nn.Module):
    def __init__(self,v,widths=(3,4,5),nf=64):
        super().__init__(); self.emb=nn.Embedding(v,32,padding_idx=0)
        self.convs=nn.ModuleList([nn.Conv1d(32,nf,w,padding=w//2) for w in widths]); self.out=nn.Linear(nf*len(widths),1)
    def forward(self,x):
        e=self.emb(x).transpose(1,2)
        return self.out(torch.cat([torch.relu(c(e)).amax(2) for c in self.convs],1)).squeeze(1)
def enc(T,stoi,L):
    a=np.zeros((len(T),L),np.int64)
    for i,t in enumerate(T):
        for j,ch in enumerate(t[:L]): a[i,j]=stoi.get(ch,1)
    return torch.from_numpy(a)
def train(X,y,seed,v,widths):
    torch.manual_seed(seed); np.random.seed(seed)
    m=Net(v,widths); opt=torch.optim.Adam(m.parameters(),lr=2e-3); lf=nn.BCEWithLogitsLoss()
    yt=torch.tensor(y,dtype=torch.float32); best=np.inf; bad=0; ep=0
    for _ in range(200):
        perm=torch.randperm(len(X)); tot=0; nb=0
        for i in range(0,len(X),128):
            idx=perm[i:i+128]; opt.zero_grad(); l=lf(m(X[idx]),yt[idx]); l.backward(); opt.step(); tot+=l.item(); nb+=1
        ep+=1; el=tot/nb; bad=bad+1 if el>best-1e-4 else 0; best=min(best,el)
        if bad>=10: break
    return m,ep
variants={'base_L64':dict(L=64,ws=(3,4,5),seedoff=0),'L128':dict(L=128,ws=(3,4,5),seedoff=0),'init_seed+100':dict(L=64,ws=(3,4,5),seedoff=100),'single_w3':dict(L=64,ws=(3,),seedoff=0)}
cats=sys.argv[1].split(','); vs=sys.argv[2].split(','); rows=[]
for c in cats:
    df=pd.read_parquet(D+c+'.parquet'); t=df.text.tolist(); y=df.label.values
    for s in range(5):
        Xtr,Xte,ytr,yte=train_test_split(t,y,test_size=0.2,stratify=y,random_state=s)
        chars=sorted(set(''.join(Xtr))); stoi={ch:i+2 for i,ch in enumerate(chars)}
        unseen=sum(1 for x in Xte for ch in x if ch not in stoi)
        for vn in vs:
            v=variants[vn]; t0=time.time()
            m,ep=train(enc(Xtr,stoi,v['L']),ytr,s+v['seedoff'],len(stoi)+2,v['ws']); m.eval()
            with torch.no_grad(): p=(torch.sigmoid(m(enc(Xte,stoi,v['L'])))>0.5).long().numpy()
            rows.append(dict(category=c,seed=s,variant=vn,f1=f1_score(yte,p),n_err=int((p!=yte).sum()),epochs=ep,unseen_chars=unseen,sec=time.time()-t0))
            print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(sys.argv[3],index=False)
