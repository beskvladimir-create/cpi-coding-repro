"""Hard subset, revised after review: (a) negatives that contain a token of the category's key phrases
(hard negatives sharing target tokens) and (b) positives with no exact key-phrase token (corrupted positives).
Pooled over 6 categories x 5 seeds; agreement of the five sklearn models on the hard subset vs on the rest."""
import sys, numpy as np, pandas as pd
REPO=sys.argv[1]; sys.path.insert(0,REPO+'/src')
from trie_classifier import tokenize
from make_synth import _categories
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
V={'unigram':lambda:CountVectorizer(binary=True),'w12':lambda:CountVectorizer(binary=True,ngram_range=(1,2)),'w13':lambda:CountVectorizer(binary=True,ngram_range=(1,3)),'char':lambda:CountVectorizer(binary=True,analyzer='char_wb',ngram_range=(3,5))}
recs=[]
for cfg in _categories():
    df=pd.read_parquet(f'{REPO}/data/synth/{cfg.name}.parquet'); t=df.text.tolist(); y=df.label.values
    key={w for p in cfg.key_phrases for w in p}
    for s in range(5):
        Xtr,Xte,ytr,yte=train_test_split(t,y,test_size=0.2,stratify=y,random_state=s); P={}
        for k,f in V.items(): v=f(); P[k]=LogisticRegression(max_iter=1000,random_state=s).fit(v.fit_transform(Xtr),ytr).predict(v.transform(Xte))
        v=CountVectorizer(binary=True); P['mlp']=MLPClassifier(hidden_layer_sizes=(256,),max_iter=80,random_state=s).fit(v.fit_transform(Xtr),ytr).predict(v.transform(Xte))
        for i,x in enumerate(Xte):
            has=bool(key & set(tokenize(x))); kind='hard_neg' if (yte[i]==0 and has) else 'corrupted_pos' if (yte[i]==1 and not has) else 'rest'
            recs.append(dict(category=cfg.name,seed=s,kind=kind,y=yte[i],**{m:P[m][i] for m in P}))
R=pd.DataFrame(recs); R.to_csv('hard_subset_items.csv',index=False)
M=['unigram','w12','w13','char','mlp']
R['agree']=R[M].nunique(axis=1)==1
out=[]
for kind,g in R.groupby('kind'):
    row=dict(kind=kind,n_items=len(g),share_of_test=len(g)/len(R),all_agree=g.agree.mean())
    for m in M: row['acc_'+m]=(g[m]==g.y).mean()
    out.append(row)
O=pd.DataFrame(out); O.to_csv('hard_subset_summary.csv',index=False); print(O.round(3).to_string())
print('cells with zero hard negatives:', int((R[R.kind=='hard_neg'].groupby(['category','seed']).size().reindex(pd.MultiIndex.from_product([R.category.unique(),range(5)]),fill_value=0)==0).sum()))
