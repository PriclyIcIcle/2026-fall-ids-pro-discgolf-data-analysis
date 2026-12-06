import warnings; warnings.filterwarnings("ignore")
from feat import *
from sklearn.metrics import silhouette_score
ref={"mpo":{0:"Taylor,McMahon,Anttila,Ellis,Klein,White,Babcock,Marwede",1:"Tuhkanen,Lizotte,Callaway,Barela,Saukkoriipi,Aderhold,Hammes,Lehtinen",2:"Krans,Williams,Tipton,Ford,Clemons,Smith,Gossage,Dickerson,Presnell,Orum",3:"Buhr,Wysocki,Heimburg,McBeth,Robinson,Redalen"},
     "fpo":{0:"Steen,Mandujano,Burge,Fajkus,Allen,Gurthie",1:"Pierce,Scoggins,Saarinen,Handley,Gannon,Donnecke",2:"Hansen,Blomroos,Salonen",3:"Huynh,Walker,Klein,Mertsch,Cox"}}
sub=['c1','c2','ob','bird','bog','over']
# user's own PC coordinates (read from picture) to fix sign of PCs
pic={"mpo":{"Buhr":(-2.45,2.1),"Tuhkanen":(3.07,1.3),"Orum":(-0.95,-1.97)},"fpo":{"Pierce":(-2.95,0.76),"Salonen":(0.45,-3.08),"Mertsch":(2.45,0.88)}}
for tag in ["mpo","fpo"]:
    F,h,d=feats(tag+".csv"); lab={}
    for c,s in ref[tag].items():
        for sn in s.split(","):
            for p in F.index:
                if p.split()[-1]==sn: lab[p]=c
    F["cl"]=[lab[p] for p in F.index]
    X=StandardScaler().fit_transform(F[sub]); pca=PCA(2).fit(X); Z=pca.transform(X)
    # sign fix vs picture
    byname={p.split()[-1]:i for i,p in enumerate(F.index)}
    for k in (0,1):
        s=sum(np.sign(Z[byname[n],k])*np.sign(xy[k]) for n,xy in pic[tag].items()); 
        if s<0: Z[:,k]*=-1
    F["pc1"],F["pc2"]=Z[:,0],Z[:,1]
    print(tag,"var",pca.explained_variance_ratio_.round(3), "pic check", {n:(round(Z[byname[n],0],2),round(Z[byname[n],1],2)) for n in pic[tag]})
    print("silhouette (user's k=4 labels):",round(silhouette_score(X,F.cl),3),"| kmeans k=2..6:",[round(silhouette_score(X,KMeans(k,n_init=20,random_state=0).fit_predict(X)),2) for k in range(2,7)])
    pr=F.groupby("cl")[sub+["over"]].mean().round(3); pr["n"]=F.groupby("cl").size(); print(pr.to_string())
    print("overall means\n",F[sub].mean().round(3).to_dict())
    F.to_csv(tag+"_clusters.csv")
    for c in range(4): print(c,[p for p in F.index[F.cl==c]])
