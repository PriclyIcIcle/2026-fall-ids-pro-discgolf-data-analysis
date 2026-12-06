import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd
from charts import *
from feat import feats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
SUB=['c1','c2','pen_ob','bird','bog','over']
NAMES={"mpo":{3:"Birdie makers",0:"Strong Circle 2",2:"Steady, few errors",1:"Penalty-prone"},
       "fpo":{1:"Birdie makers",0:"Strong Circle 1, few birdies",3:"Penalty-prone",2:"Weak putting"}}
DIV={"mpo":BLUE,"fpo":ORANGE}
def surname(p,allp):
    s=p.split()[-1]
    if sum(q.split()[-1]==s for q in allp)>1: return p.split()[0][0]+". "+s
    return s
out={}
for tag in ["mpo","fpo"]:
    F=pd.read_csv(f"{tag}_clusters.csv",index_col=0); _,h,d=feats(tag+".csv"); F["pen_ob"]=F.ob+F.pen
    X=StandardScaler().fit_transform(F[SUB]); pca=PCA(2).fit(X); Z=pca.transform(X)
    # keep user's sign convention (as in clus.py)
    F["pc1"]=F.pc1; F["pc2"]=F.pc2
    var=pca.explained_variance_ratio_; load=pd.DataFrame(pca.components_,columns=SUB).round(2)
    sil=silhouette_score(X,F.cl)
    prof=F.groupby("cl")[SUB].mean(); prof["n"]=F.groupby("cl").size()
    out[tag]={"var":[float(v) for v in var],"sil":float(sil),"prof":prof.round(4).to_dict("index"),"members":{int(c):[surname(p,F.index) for p in F.index[F.cl==c]] for c in range(4)},"load":load.to_dict("list")}
    order=list(NAMES[tag].keys())
    f=fig(1992,440); gs=f.add_gridspec(1,4,left=0.035,right=0.995,top=0.82,bottom=0.12,wspace=0.10)
    xl=(F.pc1.min()-0.5,F.pc1.max()+0.9); yl=(F.pc2.min()-0.5,F.pc2.max()+0.5)
    rend=f.canvas.get_renderer()
    for k,c in enumerate(order):
        ax=f.add_subplot(gs[0,k]); m=(F.cl==c).values
        ax.scatter(F.pc1[~m],F.pc2[~m],s=55,color=GRAY,zorder=2,edgecolor="none",alpha=.9)
        ax.scatter(F.pc1[m],F.pc2[m],s=105,color=DIV[tag],zorder=4,edgecolor=INK,linewidth=1.8)
        ax.axhline(0,color=GRID,lw=1.2,zorder=0); ax.axvline(0,color=GRID,lw=1.2,zorder=0)
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values(): s_.set_color(GRID); s_.set_linewidth(1.6)
        ax.set_title(f"{NAMES[tag][c]}  ({m.sum()})",fontsize=18,loc="left",pad=10,fontweight="bold")
        # greedy label placement with leader lines
        pts=F[m].sort_values("pc2"); placed=[]; allpx=ax.transData.transform(F[["pc1","pc2"]].values); hipx=ax.transData.transform(F[m][["pc1","pc2"]].values)
        cands=[]
        for r in (11,26,44,64):
            for ang in (0,45,-45,90,-90,135,-135,180):
                dx=r*np.cos(np.radians(ang)); dy=r*np.sin(np.radians(ang))
                ha="left" if dx>3 else ("right" if dx<-3 else "center"); va="bottom" if dy>3 else ("top" if dy<-3 else "center")
                cands.append((dx,dy,ha,va,r))
        labs={p:surname(p,F.index) for p in pts.index}; bbs={}; choice={}
        def cost(p,row,cand):
            dx,dy,ha,va,r=cand
            t=ax.annotate(labs[p],(row.pc1,row.pc2),xytext=(dx,dy),textcoords="offset points",ha=ha,va=va,fontsize=13.5)
            bb=t.get_window_extent(rend); t.remove(); big=bb.expanded(1.04,1.15); ab=ax.get_window_extent(rend)
            pen=sum(big.overlaps(q) for pp,q in bbs.items() if pp!=p)*10+sum((bb.x0-7<px<bb.x1+7 and bb.y0-7<py<bb.y1+7) for px,py in hipx)*3+sum((bb.x0-5<px<bb.x1+5 and bb.y0-5<py<bb.y1+5) for px,py in allpx)*0.5+(0 if (ab.x0<=bb.x0 and bb.x1<=ab.x1 and ab.y0<=bb.y0 and bb.y1<=ab.y1) else 40)+r/12
            return pen,big
        for it in range(4):
            for p,row in pts.iterrows():
                best=min(((*cost(p,row,c),c) for c in cands),key=lambda t:t[0]); choice[p]=best[2]; bbs[p]=best[1]
        for p,row in pts.iterrows():
            dx,dy,ha,va,r=choice[p]
            ax.annotate(labs[p],(row.pc1,row.pc2),xytext=(dx,dy),textcoords="offset points",ha=ha,va=va,fontsize=13.5,zorder=6,color=INK,arrowprops=(dict(arrowstyle="-",color=MUTED,lw=1.1,shrinkA=0,shrinkB=7) if r>=26 else None))
        if k==0:
            ax.set_xlabel("PC1: overall level (better to the left)",fontsize=13.5,labelpad=6,loc="left",color=MUTED)
            ax.set_ylabel("PC2: "+("Circle 2 putting, penalties" if tag=="mpo" else "putting accuracy"),fontsize=13.5,labelpad=6,color=MUTED)
    save(f,f"fig_cl_{tag}")
json.dump(out,open("clusters.json","w"),indent=1)
for t in out:
    print(t,"var",np.round(out[t]["var"],3),"sil",round(out[t]["sil"],3)); 
    for c,v in out[t]["prof"].items(): print(c,NAMES[t][int(c)],{k:round(x,3) for k,x in v.items()})
    print(out[t]["members"]); print(out[t]["load"])
