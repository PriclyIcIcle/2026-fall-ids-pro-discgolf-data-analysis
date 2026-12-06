import pandas as pd, numpy as np, itertools
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari
K=["player","event_id","round","hole"]
def feats(path):
    df=pd.read_csv(path); d=df.sort_values(K+["throw"]).copy()
    g=d.groupby(K)
    h=g.agg(par=("par","first"),strokes=("throw","max")).reset_index(); h["over"]=h.strokes-h.par
    h=h.merge(g.location.last().reset_index(name="result"),on=K)
    fp=d[d.is_putt].groupby(K).throw.min().reset_index(name="fp"); h=h.merge(fp,on=K,how="left")
    h["gir"]=h.fp<=h.par-1
    h["ob"]=g.location.apply(lambda s:(s=="OB").sum()).values
    h["pen"]=g.location.apply(lambda s:(s=="Penalty").sum()).values
    h["fw"]=g.location.apply(lambda s:(s=="Fairway").sum()).values
    h["bird"]=h.result.isin(["Birdie","Eagle","Ace"]); h["par_"]=h.result=="Par"; h["bog"]=h.over>=1
    P=d[d.is_putt]
    F=P.groupby(["player","prev_location"]).putt_made.mean().unstack()[["Circle 1","Circle 2"]]; F.columns=["c1","c2"]
    n=P.groupby(["player","prev_location"]).putt_made.size().unstack()[["Circle 1","Circle 2"]]; F["n1"]=n["Circle 1"]/h.groupby("player").size(); F["n2"]=n["Circle 2"]/h.groupby("player").size()
    H=h.groupby("player").agg(gir=("gir","mean"),ob=("ob","mean"),pen=("pen","mean"),bird=("bird","mean"),par_=("par_","mean"),bog=("bog","mean"),over=("over","mean"),holes=("over","size"))
    return F.join(H),h,d
if __name__=="__main__":
    ref={"mpo":{0:"Taylor,McMahon,Anttila,Ellis,Klein,White,Babcock,Marwede",1:"Tuhkanen,Lizotte,Callaway,Barela,Saukkoriipi,Aderhold,Hammes,Lehtinen",2:"Krans,Williams,Tipton,Ford,Clemons,Smith,Gossage,Dickerson,Presnell,Orum",3:"Buhr,Wysocki,Heimburg,McBeth,Robinson,Redalen"},
         "fpo":{0:"Steen,Mandujano,Burge,Fajkus,Allen,Gurthie",1:"Pierce,Scoggins,Saarinen,Handley,Gannon,Donnecke",2:"Hansen,Blomroos,Salonen",3:"Huynh,Walker,Klein,Mertsch,Cox"}}
    for tag in ["mpo","fpo"]:
        F,h,d=feats(tag+".csv"); print(tag,len(F)); 
        sur={p:p.split()[-1] for p in F.index}
        print([p for p in F.index if sum(v==sur[p] for v in sur.values())>1])
        print(F.round(3).head(3))
