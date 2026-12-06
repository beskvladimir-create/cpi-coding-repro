import sys, numpy as np, pandas as pd
REPO=sys.argv[1]; sys.path.insert(0,REPO+'/src')
from trie_classifier import build_classifier, tokenize
from make_synth import _categories
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
tries={t.name:t for t in build_classifier()}; cfgs={c.name:c for c in _categories()}
V={'unigram':lambda:CountVectorizer(binary=True),'w12':lambda:CountVectorizer(binary=True,ngram_range=(1,2)),'w13':lambda:CountVectorizer(binary=True,ngram_range=(1,3)),'char':lambda:CountVectorizer(binary=True,analyzer='char_wb',ngram_range=(3,5))}
rr=[];ar=[]
for c in cfgs:
    df=pd.read_parquet(f'{REPO}/data/synth/{c}.parquet'); t=df.text.tolist(); y=df.label.values
    keytoks={w for p in cfgs[c].key_phrases for w in p}
    for s in range(5):
        Xtr,Xte,ytr,yte=train_test_split(t,y,test_size=0.2,stratify=y,random_state=s)
        preds={}
        for k,f in V.items():
            v=f(); preds[k]=LogisticRegression(max_iter=1000,random_state=s).fit(v.fit_transform(Xtr),ytr).predict(v.transform(Xte))
        v=CountVectorizer(binary=True); preds['mlp']=MLPClassifier(hidden_layer_sizes=(256,),max_iter=80,random_state=s).fit(v.fit_transform(Xtr),ytr).predict(v.transform(Xte))
        adm=np.array([tries[c].admits(tokenize(x)) for x in Xte])
        for k in ['unigram','char']:
            pa=preds[k]; pb=pa*adm
            for pol,p,share in [('confirm_all',pa,1.0),('rules_then_confirm',pb,adm.mean())]:
                rr.append(dict(category=c,seed=s,model=k,policy=pol,recall=recall_score(yte,p),precision=precision_score(yte,p,zero_division=0),f1=f1_score(yte,p),share_to_model=share))
        amb=np.array([bool(keytoks & set(tokenize(x))) for x in Xte])
        P=np.vstack([preds[k] for k in ['unigram','w12','w13','char','mlp']])
        agree=(P[:,amb].min(0)==P[:,amb].max(0)).mean()
        row=dict(category=c,seed=s,n_subset=int(amb.sum()),pos_in_subset=int(yte[amb].sum()),neg_in_subset=int((1-yte[amb]).sum()),all_models_agree=agree)
        for k in preds: row['f1_'+k]=f1_score(yte[amb],preds[k][amb]); row['acc_neg_'+k]=(preds[k][amb][yte[amb]==0]==0).mean()
        ar.append(row)
R=pd.DataFrame(rr); A=pd.DataFrame(ar)
R.to_csv('routing_policies.csv',index=False); A.to_csv('ambiguous_subset.csv',index=False)
print(R.groupby(['model','policy'])[['recall','precision','f1','share_to_model']].mean().round(3))
print(A.drop(columns=['category','seed']).mean().round(3))
