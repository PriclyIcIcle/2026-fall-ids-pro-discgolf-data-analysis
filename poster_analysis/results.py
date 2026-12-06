import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from scipy.stats import pearsonr, spearmanr
keys=["player","event_id","round","hole"]
num=["throw","par","round"]; cat=["prev_location","lie_before","player","player_zone"]
def mk(est,c=cat,n=num):
    return make_pipeline(ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),c),("num",StandardScaler(),n)]),est)
def sc(y,p): return dict(auc=roc_auc_score(y,p),ll=log_loss(y,p),acc=accuracy_score(y,p>=.5))
def run(tag):
    df=pd.read_csv(tag+".csv"); d=df.sort_values(keys+["throw"]).copy()
    d["lie_before"]=d.groupby(keys)["prev_location"].shift().fillna("None"); d["player_zone"]=d.player+" | "+d.prev_location
    P=d[d.is_putt]; tr=P[P.event_id.isin([88299,88301])]; te=P[P.event_id==88302]
    y=tr.putt_made.astype(int); yt=te.putt_made.astype(int)
    R={"throws":len(df),"players":int(df.player.nunique()),"putts":len(P),"train":len(tr),"test":len(te),"make_all":P.putt_made.mean(),
       "c1_rate":P[P.prev_location=="Circle 1"].putt_made.mean(),"c2_rate":P[P.prev_location=="Circle 2"].putt_made.mean(),
       "c1_n":int((P.prev_location=="Circle 1").sum()),"c2_n":int((P.prev_location=="Circle 2").sum())}
    R["majority"]=sc(yt,np.full(len(te),y.mean()))
    zr=y.groupby(tr.prev_location).mean(); R["zone"]=sc(yt,te.prev_location.map(zr).to_numpy())
    m=mk(LogisticRegression(C=.1,max_iter=5000)).fit(tr,y); R["logreg"]=sc(yt,m.predict_proba(te)[:,1])
    # CV on train
    g=tr.event_id.astype(str)+"-"+tr["round"].astype(str)
    def cv(mod,X): return sc(y,cross_val_predict(mod,X,y,groups=g,cv=LeaveOneGroupOut(),method="predict_proba")[:,1])
    R["cv_logreg"]=cv(mk(LogisticRegression(C=.1,max_iter=5000)),tr)
    R["cv_zone_ctx"]=cv(mk(LogisticRegression(C=1,max_iter=5000),["prev_location","lie_before"]),tr)
    R["cv_rf"]=cv(mk(RandomForestClassifier(n_estimators=300,min_samples_leaf=20,random_state=0)),tr)
    # leak
    lk=tr.assign(dist=tr.prev_distance_m.fillna(0),has_dist=tr.prev_distance_m.notna().astype(int))
    R["cv_leak"]=cv(mk(LogisticRegression(C=.1,max_iter=5000),n=num+["dist","has_dist"]),lk)
    R["nodist_putts"]=int(P.prev_distance_m.isna().sum()); R["nodist_made"]=int(P[P.prev_distance_m.isna()].putt_made.sum())
    # players
    ma=mk(LogisticRegression(C=.1,max_iter=5000)).fit(P,P.putt_made.astype(int)); rows=[]
    for z in ["Circle 1","Circle 2"]:
        same=P[P.prev_location==z]
        for nm in sorted(P.player.unique()):
            own=same[same.player==nm]; q=same.assign(player=nm,player_zone=nm+" | "+z)
            rows.append(dict(player=nm,circle=z,putts=len(own),made=int(own.putt_made.sum()),observed=own.putt_made.mean(),model=ma.predict_proba(q)[:,1].mean()))
    pl=pd.DataFrame(rows); n,p,zz=pl.putts,pl.observed,1.96
    mid=(p+zz**2/(2*n))/(1+zz**2/n); half=zz*np.sqrt(p*(1-p)/n+zz**2/(4*n**2))/(1+zz**2/n); pl["lo"]=mid-half; pl["hi"]=mid+half
    pl.to_csv(f"{tag}_players.csv",index=False)
    # hole table
    gg=d.groupby(keys); h=gg.agg(par=("par","first"),strokes=("throw","max")).reset_index(); h["over"]=h.strokes-h.par
    pe=h.groupby(["player","event_id"]).agg(holes=("over","size"),over=("over","sum")).reset_index()
    pu=P.groupby(["player","event_id"]).putt_made.agg(missed=lambda s:(s==0).sum()).reset_index()
    pe=pe.merge(pu,on=["player","event_id"]); pe["over_per_hole"]=pe.over/pe.holes; pe["missed_per_hole"]=pe.missed/pe.holes
    c=P.groupby(["player","event_id","prev_location"]).putt_made.mean().unstack().reset_index(); pe=pe.merge(c,on=["player","event_id"])
    pe.to_csv(f"{tag}_pe.csv",index=False)
    R["r_score_missed"]=pearsonr(pe.over_per_hole,pe.missed_per_hole)[0]; R["n_pe"]=len(pe)
    R["r_score_c1"]=pearsonr(pe.over_per_hole,pe["Circle 1"])[0]; R["r_score_c2"]=pearsonr(pe.over_per_hole,pe["Circle 2"])[0]
    R["p_score_missed"]=pearsonr(pe.over_per_hole,pe.missed_per_hole)[1]
    for nm,col in [("c2","Circle 2"),("c1","Circle 1"),("score","over_per_hole")]:
        w=pe.pivot(index="player",columns="event_id",values=col).corr(method="spearman"); 
        R["persist_"+nm]=[float(w.loc[a,b]) for a,b in [(88299,88301),(88299,88302),(88301,88302)]]
    return R,d,h,pl
if __name__=="__main__":
    out={}
    for t in ["mpo","fpo"]:
        R,d,h,pl=run(t); out[t]=R; print(t,json.dumps(R,indent=1,default=float))
    json.dump(out,open("results.json","w"),indent=1,default=float)
