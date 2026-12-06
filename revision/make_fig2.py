import sys, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'dejavuserif','font.size':11})
d=pd.read_csv(sys.argv[1]); cm=d.groupby(['model','category']).f1.mean().reset_index()
lab={'Char CNN':'Char CNN','Char n-gram(3-5) + LogReg':'Char $n$-gram(3–5) + LogReg','fastText embeddings + LogReg':'fastText + LogReg',
'BoW+MLP(256)':'BoW + MLP(256)','TF-IDF unigram + LogReg':'TF-IDF unigram + LogReg','Word 1-2-gram + LogReg':'Word 1–2-gram + LogReg',
'Unigram BoW + LogReg':'Unigram BoW + LogReg','Word 1-3-gram + LogReg':'Word 1–3-gram + LogReg','CNN':'CNN','LSTM':'LSTM'}
order=cm.groupby('model').f1.mean().sort_values(ascending=False).index.tolist()
fig,ax=plt.subplots(figsize=(8.8,6.4))
for i,m in enumerate(order):
    v=cm[cm.model==m].f1; y=len(order)-1-i
    ax.scatter(v,[y]*len(v),facecolors='none',edgecolors='0.45',s=45,lw=1.4,zorder=3)
    ax.plot([v.mean()]*2,[y-0.17,y+0.17],color='0.1',lw=3,zorder=4)
    ax.text(1.0045,y,f'{v.mean():.3f}',va='center',color='0.2')
ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[m] for m in order][::-1])
ax.set_xlim(0.94,1.012); ax.set_ylim(-0.6,len(order)-0.4)
for x in [0.95,0.96,0.97,0.98,0.99,1.00,1.01]: ax.axvline(x,color='0.85',lw=0.7,zorder=0)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
ax.set_xlabel('$F_1$ per category (open circles) and mean over the six categories (bar)')
fig.tight_layout(); fig.savefig(sys.argv[2],dpi=200)
