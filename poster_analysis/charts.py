import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, pearsonr
plt.rcParams.update({"svg.fonttype":"path","font.family":"Inter","axes.edgecolor":"#6B756F","axes.linewidth":1.4,
  "xtick.color":"#1A2320","ytick.color":"#1A2320","text.color":"#1A2320","axes.labelcolor":"#1A2320","axes.titleweight":"bold",
  "figure.facecolor":"none","axes.facecolor":"none","savefig.transparent":True,"xtick.major.width":1.2,"ytick.major.width":1.2})
INK="#1A2320"; MUTED="#4A5650"; GRID="#D9D3C4"; GRAY="#B9B3A3"; BLUE="#257de0"; ORANGE="#f47230"; DBLUE="#1757ac"; DORANGE="#b4470f"
R=json.load(open("results.json"))
PX=96.0
def fig(w,h): return plt.figure(figsize=(w/PX,h/PX),dpi=PX)
def save(f,name): f.savefig(f"figures_svg/{name}.svg",format="svg"); plt.close(f)

# ---------- A: model comparison
def figA():
    f=fig(968,500); 
    names=["Majority class","Circle rule","Logistic\nregression"]; keys=["majority","zone","logreg"]
    gs=f.add_gridspec(1,2,left=0.26,right=0.975,top=0.78,bottom=0.13,wspace=0.22)
    for j,(metric,title,xmax,fmt) in enumerate([("auc","ROC AUC (higher is better)",1.0,"{:.2f}"),("ll","Log loss (lower is better)",0.7,"{:.2f}")]):
        ax=f.add_subplot(gs[0,j]); y0=np.arange(3)[::-1]
        for k,(div,col,off) in enumerate([("mpo",BLUE,0.19),("fpo",ORANGE,-0.19)]):
            v=[R[div][m][metric] for m in keys]
            ax.barh(y0+off,v,height=0.34,color=col,zorder=3)
            for yy,vv in zip(y0+off,v): ax.text(vv+xmax*0.015,yy,fmt.format(vv),va="center",fontsize=17,color=INK,fontweight="semibold")
        ax.set_xlim(0,xmax); ax.set_ylim(-0.6,2.6); ax.set_yticks(y0); 
        ax.set_yticklabels(names if j==0 else [],fontsize=18); 
        ax.set_xticks([0,.5,1.0] if j==0 else [0,.3,.6]); ax.tick_params(axis="x",labelsize=16,length=5); ax.tick_params(axis="y",length=0)
        ax.set_title(title,fontsize=18,loc="left",pad=14,fontweight="semibold")
        for s in ("top","right","left"): ax.spines[s].set_visible(False)
        ax.xaxis.grid(True,color=GRID,lw=1.2,zorder=0); ax.set_axisbelow(True)
        if j==0: ax.axvline(0.5,color=MUTED,lw=1.4,ls=(0,(4,3)),zorder=4)
    h=[Line2D([0],[0],marker="s",color="none",markerfacecolor=BLUE,markersize=14,label="MPO"),Line2D([0],[0],marker="s",color="none",markerfacecolor=ORANGE,markersize=14,label="FPO")]
    f.legend(handles=h,loc="upper left",bbox_to_anchor=(0.0,1.0),ncol=2,frameon=False,fontsize=18,handletextpad=0.3,columnspacing=1.2)
    save(f,"fig_models")

# ---------- C: Circle 2 players
def figC():
    pl=pd.read_csv("mpo_players.csv"); c=pl[pl.circle=="Circle 2"].sort_values("model",ascending=False).reset_index(drop=True)
    n=len(c); H=int(100+n*27+72); f=fig(968,H)
    ax=f.add_axes([0.285,72/H,0.69,(H-72-100)/H])
    y=np.arange(n)[::-1]
    ax.hlines(y,c.lo*100,c.hi*100,color=BLUE,lw=5,alpha=0.45,zorder=2,capstyle="round")
    ax.scatter(c.observed*100,y,s=95,color=BLUE,zorder=3,edgecolor="#F5F1E8",linewidth=1.5)
    ax.scatter(c.model*100,y,s=120,marker="D",color=INK,zorder=4,edgecolor="#F5F1E8",linewidth=1.2)
    ax.set_yticks(y); ax.set_yticklabels([f"{p}" for p in c.player],fontsize=14); ax.tick_params(axis="y",length=0,pad=8)
    ax.set_ylim(-0.7,n-0.3); ax.set_xlim(0,65); ax.set_xticks([0,10,20,30,40,50,60]); ax.tick_params(axis="x",labelsize=16)
    ax.set_xlabel("Circle 2 make rate (%)",fontsize=18,labelpad=10)
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.xaxis.grid(True,color=GRID,lw=1.2,zorder=0); ax.set_axisbelow(True)
    ax.axvline(R["mpo"]["c2_rate"]*100,color=MUTED,lw=1.4,ls=(0,(4,3)),zorder=1)
    ax.text(R["mpo"]["c2_rate"]*100+0.8,n-0.15,f'all players {R["mpo"]["c2_rate"]*100:.0f}%',fontsize=14,color=MUTED,va="bottom",ha="left")
    h=[Line2D([0],[0],marker="o",color=BLUE,lw=5,alpha=.9,markersize=10,label="Observed, 95% interval"),Line2D([0],[0],marker="D",color="none",markerfacecolor=INK,markersize=10,label="Model estimate")]
    f.legend(handles=h,loc="upper left",bbox_to_anchor=(0.0,1.0),ncol=2,frameon=False,fontsize=17,handletextpad=0.5,columnspacing=1.2)
    save(f,"fig_c2"); return c

# ---------- D: StatMando check
def figD():
    sm=pd.read_csv("statmando_2025.csv"); pl=pd.read_csv("mpo_players.csv"); out={}
    f=fig(968,430); gs=f.add_gridspec(1,2,left=0.115,right=0.985,top=0.85,bottom=0.21,wspace=0.30)
    for j,(zone,col,title,xl,yl) in enumerate([("Circle 1","c1x","Circle 1","Model estimate (%)","StatMando season (%)"),("Circle 2","c2","Circle 2","Model estimate (%)",None)]):
        r=pl[pl.circle==zone].merge(sm,on="player"); rho=spearmanr(r.model,r[col]).statistic; out[zone]=(rho,len(r))
        ax=f.add_subplot(gs[0,j]); ax.scatter(r.model*100,r[col],s=90,color=BLUE,zorder=3,edgecolor="#F5F1E8",linewidth=1.2)
        b=np.polyfit(r.model*100,r[col],1); xs=np.linspace((r.model*100).min(),(r.model*100).max(),20); ax.plot(xs,np.polyval(b,xs),color=INK,lw=2.2,zorder=2)
        ax.set_title(title+" — Spearman ρ = %.2f"%rho,fontsize=17,loc="left",pad=14,fontweight="semibold")
        ax.set_xlabel(xl,fontsize=17,labelpad=8); 
        if yl: ax.set_ylabel(yl,fontsize=17,labelpad=8)
        ax.tick_params(labelsize=15)
        for s in ("top","right"): ax.spines[s].set_visible(False)
        ax.grid(True,color=GRID,lw=1.2,zorder=0); ax.set_axisbelow(True)
    save(f,"fig_stat"); return out

# ---------- E: score vs putting
def figE():
    f=fig(968,430); gs=f.add_gridspec(1,2,left=0.115,right=0.985,top=0.85,bottom=0.21,wspace=0.30); out={}
    for j,(div,col,lab) in enumerate([("mpo",BLUE,"MPO"),("fpo",ORANGE,"FPO")]):
        pe=pd.read_csv(f"{div}_pe.csv"); r,p=pearsonr(pe.missed_per_hole,pe.over_per_hole); out[div]=(r,p,len(pe))
        ax=f.add_subplot(gs[0,j]); ax.scatter(pe.missed_per_hole,pe.over_per_hole,s=80,color=col,alpha=.8,zorder=3,edgecolor="#F5F1E8",linewidth=1)
        b=np.polyfit(pe.missed_per_hole,pe.over_per_hole,1); xs=np.linspace(pe.missed_per_hole.min(),pe.missed_per_hole.max(),20); ax.plot(xs,np.polyval(b,xs),color=INK,lw=2.2,zorder=4)
        ax.set_title(f"{lab}: r = {r:.2f}"+(" (p < 0.001)" if p<0.001 else f" (p = {p:.2f})"),fontsize=17,loc="left",pad=14,fontweight="semibold")
        ax.set_xlabel("Missed putts per hole",fontsize=17,labelpad=8)
        if j==0: ax.set_ylabel("Strokes vs par per hole",fontsize=17,labelpad=8)
        ax.tick_params(labelsize=15)
        for s in ("top","right"): ax.spines[s].set_visible(False)
        ax.grid(True,color=GRID,lw=1.2,zorder=0); ax.set_axisbelow(True)
    save(f,"fig_score"); return out

if __name__=="__main__":
    figA(); c=figC(); print("D",figD()); print("E",figE())
    print(c[["player","putts","observed","model","lo","hi"]].round(3).to_string())
