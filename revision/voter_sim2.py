"""Model as an extra voter (Section 4.3.2), revised after review.
Baselines on the same items: majority, reliability-weighted (humans), Dawid-Skene (humans), log-odds (humans).
Model with the annotators' cap (2.0) and with a cap of 1.0, with/without a 20% human-only share.
Two model error modes: 'random' (5% errors, independent of humans) and 'correlated' (8% errors placed
preferentially on items where the human majority is wrong).
Log-odds weight estimated leave-self-out (agreement with the consensus of the other voters), priors Beta(3,1) and Beta(1,1)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]+'/src'); import consensus_sim as cs
N, NA = cs.N_ITEMS, cs.N_ANNOTATORS
def model_votes(rng, truth, mode, hum_wrong):
    if mode=='random': wrong = rng.rand(N) < 0.05
    else:
        n = int(0.08*N)   # 8% of items wrong, placed six times as often where the human majority is wrong
        w = np.where(hum_wrong, 6.0, 1.0); w = w/w.sum(); idx = rng.choice(N, n, replace=False, p=w)
        wrong = np.zeros(N, bool); wrong[idx] = True
    lab = np.where(wrong, 1-truth, truth); return np.where(lab==1,1,-1), wrong
def rw(votes, voters, mv, rng, model_cap=2.0, human_only=None):
    r=np.full(NA+1, cs.R_INIT); out=[]
    for i in range(N):
        vs=list(votes[i]); vo=list(voters[i])
        if mv is not None and not (human_only is not None and human_only[i]): vs.append(mv[i]); vo.append(NA)
        vs=np.array(vs); vo=np.array(vo); O=float((r[vo]*vs).sum()); y=1 if O>0 else 0 if O<0 else rng.randint(2); out.append(y); yv=1 if y else -1
        for j,a in enumerate(vo):
            cap = model_cap if a==NA else cs.R_CAP
            r[a] = min(cap, r[a]+cs.R_DELTA) if vs[j]==yv else max(0.0, r[a]-cs.R_DELTA)
    return np.array(out)
def logodds(votes, voters, mv, rng, a0, b0):
    ag=np.full(NA+1,a0); se=np.full(NA+1,a0+b0); out=[]
    for i in range(N):
        vs=list(votes[i]); vo=list(voters[i])
        if mv is not None: vs.append(mv[i]); vo.append(NA)
        vs=np.array(vs); vo=np.array(vo); p=np.clip(ag[vo]/se[vo],1e-3,1-1e-3); w=np.log(p/(1-p))
        O=float((w*vs).sum()); y=1 if O>0 else 0 if O<0 else rng.randint(2); out.append(y)
        for j,a in enumerate(vo):   # leave-self-out: agreement with the consensus of the other voters
            Oo=O-w[j]*vs[j]; yo=1 if Oo>0 else -1 if Oo<0 else 0
            if yo!=0: se[a]+=1; ag[a]+= (vs[j]==yo)
    return np.array(out)
rows=[]
for k in cs.K_VALUES:
    for run in range(int(sys.argv[2])):
        rng=np.random.RandomState(1000*k+run); truth=np.array([1]*(N//2)+[0]*(N-N//2)); rng.shuffle(truth)
        acc=cs._sample_accuracies(rng); votes,voters=cs._generate_votes(rng,truth,acc,k)
        base={'majority':cs._majority(votes,voters,rng),'rw_humans':rw(votes,voters,None,rng),'ds_humans':cs._dawid_skene(votes,voters,rng),
              'logodds_humans_b31':logodds(votes,voters,None,rng,3,1),'logodds_humans_b11':logodds(votes,voters,None,rng,1,1)}
        hum_wrong = base['majority']!=truth
        for mode in ['random','correlated']:
            mv,wrong=model_votes(rng,truth,mode,hum_wrong); ho=rng.rand(N)<0.2
            res=dict(base)
            res.update({'model_cap2':rw(votes,voters,mv,rng,2.0),'model_cap1':rw(votes,voters,mv,rng,1.0),'model_cap1_human20':rw(votes,voters,mv,rng,1.0,ho),
                        'model_logodds_b31':logodds(votes,voters,mv,rng,3,1),'model_logodds_b11':logodds(votes,voters,mv,rng,1,1)})
            for name,y in res.items():
                rows.append(dict(k=k,run=run,mode=mode,condition=name,acc=(y==truth).mean(),acc_on_model_errors=(y[wrong]==truth[wrong]).mean()))
D=pd.DataFrame(rows); D.to_csv('voter_sim2.csv',index=False)
for mode in ['random','correlated']:
    print('==',mode); print(D[D['mode']==mode].groupby(['condition','k'])[['acc','acc_on_model_errors']].mean().unstack('k').round(3).to_string())
