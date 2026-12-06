"""Derived numbers for the revision (release 2.2.0). Usage: python revision/revision_numbers.py <repo root>.
Reads the released results (results/) and the new runs (revision/results/), writes the derived tables to revision/results/."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
S=sys.argv[1]; R=S+'/results/'; N=S+'/revision/results/'; O=N
sys.path.insert(0,S+'/src'); from bands import describe; from significance import holm
ref=pd.read_csv(R+'significance_per_seed.csv')
new=pd.concat([pd.read_csv(N+'new_cnn.csv').query("model=='char_cnn'"),
               pd.read_csv(N+'new_tfidf.csv'),
               pd.read_csv(N+'new_ft.csv')])
new['model']=new.model.map({'char_cnn':'Char CNN','tfidf':'TF-IDF unigram + LogReg','fasttext':'fastText embeddings + LogReg'})
new['f1']=new.f1.round(6)          # released per-seed F1 are rounded to 6 places
ps=pd.concat([ref,new[['category','seed','model','f1']]]); ps.to_csv(O+'per_seed_all.csv',index=False)
# Table 2 extended
rows=[]
for m,g in ps.groupby('model'):
    cm=g.groupby('category').f1.mean(); sd=g.groupby('category').f1.std(ddof=1).mean()
    rows.append(dict(model=m,mean_f1=cm.mean(),seed_sd=sd,cat_min=cm.min(),cat_max=cm.max()))
T2=pd.DataFrame(rows).sort_values('mean_f1',ascending=False); T2.to_csv(O+'table2_extended.csv',index=False); print(T2.round(4).to_string(index=False))
# pairwise, all 10 scratch models
W=ps.pivot_table(index=['category','seed'],columns='model',values='f1'); ms=list(W.columns); pr=[]
for i,a in enumerate(ms):
    for b in ms[i+1:]:
        d=(W[a]-W[b]).round(6); aw=int((d>0).sum()); bw=int((d<0).sum()); t=int((d==0).sum())
        p=wilcoxon(W[a],W[b],zero_method='wilcox').pvalue if (d!=0).any() else 1.0
        x=describe(aw,bw,d.mean()); lead,oth=(a,b) if x['leader']=='a' else (b,a); lw,ow=(aw,bw) if x['leader']=='a' else (bw,aw)
        pr.append(dict(leader=lead,other=oth,leader_wins=lw,other_wins=ow,ties=t,mean_diff_points=abs(d.mean())*100,share=x['leader_share_non_tied'],band=x['band'],p=p))
P=pd.DataFrame(pr); P['holm_p']=holm(P.p.tolist()); P.sort_values('mean_diff_points',ascending=False).to_csv(O+'pairwise_all10.csv',index=False)
for m in ['Char CNN','TF-IDF unigram + LogReg','fastText embeddings + LogReg']:
    print('\n',m); print(P[(P.leader==m)|(P.other==m)][['leader','other','leader_wins','other_wins','ties','mean_diff_points','band','holm_p']].round(4).to_string(index=False))
# pretrained vs new models (pretrained F1 at 4 dp)
pt=pd.read_csv(R+'pretrained/pretrained_per_run_from_log.csv'); pw=pt.pivot_table(index=['category','seed'],columns='model',values='f1'); out=[]
for a in pw.columns:
    for b in ['Char CNN','TF-IDF unigram + LogReg','fastText embeddings + LogReg']:
        d=(pw[a]-W[b].round(4)).round(6); out.append(dict(pretrained=a,vs=b,wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()),mean_diff_points=d.mean()*100))
PT=pd.DataFrame(out); PT.to_csv(O+'pretrained_vs_new.csv',index=False); print('\n',PT.round(3).to_string(index=False))
# hard subset incl CNNs
H=pd.read_csv(N+'hard_subset_items.csv'); C=pd.read_csv(N+'hard_cnn_items.csv')
H['i']=H.groupby(['category','seed']).cumcount(); H=H.merge(C[['category','seed','i','char_cnn','word_cnn']],on=['category','seed','i'])
cols=['unigram','w12','w13','mlp','word_cnn','char','char_cnn']; hs=[]
for kind,g in H.groupby('kind'):
    r=dict(kind=kind,n=len(g),share_test=len(g)/len(H),share_pos=(len(g)/(H.y==1).sum() if kind=='corrupted_pos' else np.nan))
    for c in cols: r[c]=(g[c]==g.y).mean()
    hs.append(r)
HS=pd.DataFrame(hs); HS.to_csv(O+'hard_subset_table.csv',index=False); print('\n',HS.round(3).to_string(index=False))
# learning curve
LC=pd.read_csv(N+'learning_curve_char_vs_unigram.csv'); LCT=LC.pivot_table(index=['model','category'],columns='n_train_examples',values='f1_mean'); LCT.to_csv(O+'learning_curve_both.csv'); print('\n',LC.groupby(['model','n_train_examples']).f1_mean.agg(['mean','min','max']).round(3))
# routing
RT=pd.read_csv(N+'routing_policies.csv').groupby(['model','policy'])[['recall','precision','f1','share_to_model']].mean(); RT.to_csv(O+'routing_table.csv'); print('\n',RT.round(3))
# voter
V=pd.read_csv(N+'voter_sim2.csv'); V=V[~V.condition.str.contains('b11')]
VT=V.groupby(['mode','condition','k'])[['acc','acc_on_model_errors']].mean().unstack('k'); VT.to_csv(O+'voter_table.csv'); print('\n',VT.round(3).to_string())
# cost
CO=pd.read_csv(N+'cost_protocolD.csv').groupby('model')[['fit_s','items_per_s']].median(); CO.to_csv(O+'cost_session2.csv'); print('\n',CO)
