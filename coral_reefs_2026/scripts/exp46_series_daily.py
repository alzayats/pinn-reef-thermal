"""Daily means of each logger deployment (not averaged by depth) at the reefs with deep loggers, cleaned as in the paper -> outputs/exp46/series_daily.pkl, for exp46_winter_screen.py"""
import contextlib, io, sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import os; R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,R+"/scripts"); import exp36_data as e
O=R+"/outputs/exp46/"; OLD=["davies_reef","kelso_reef","myrmidon_reef","rib_reef"]
NEW=["lagoon_reef","raine_island","turner_cay","east_cay","sand_bank_no7","tydeman_cay"]
def new(r):
    b=io.StringIO()
    with contextlib.redirect_stdout(b): s=e.sat(r); h,_=e.loggers(r,s)
    h["day"]=(h.time+pd.Timedelta(hours=10)).dt.tz_localize(None).dt.floor("D"); h["hr"]=(h.time+pd.Timedelta(hours=10)).dt.hour
    g=["series","file","depth","day"]; D=h.groupby(g).temperature.agg(T="mean",n="size").reset_index(); D=D.merge(h[h.hr<6].groupby(g).temperature.mean().rename("Tn").reset_index(),on=g,how="left")
    D=D[D.n>=20].merge(s[["day","CRW_SST","CRW_DHW","MMM"]].dropna(subset=["CRW_SST"]),on="day"); return D.assign(reef=r)
def old():
    S=pd.read_csv(R+"/outputs/exp20/crw.csv",parse_dates=["day"]); H=pd.read_pickle(R+"/outputs/exp17/hourly.pkl"); lt=H.time+pd.Timedelta(hours=10); H["day"]=lt.dt.tz_localize(None).dt.floor("D"); H["hr"]=lt.dt.hour
    g=["reef","site","file","depth","day"]; D=H.groupby(g).temperature.agg(T="mean",n="size").reset_index().merge(H[H.hr<6].groupby(g).temperature.mean().rename("Tn").reset_index(),on=g,how="left"); D=D[D.n>=20]
    k=D.groupby("file").day; D=D[(D.day-k.transform("min")>=pd.Timedelta(days=2))&(k.transform("max")-D.day>=pd.Timedelta(days=2))]
    D["b"]=D.groupby("file").day.transform(lambda x:(x-x.min()).dt.days//90); D=D.merge(pd.read_csv(R+"/outputs/exp20/qc_blocks.csv")[["file","b","dev","ref"]],on=["file","b"]).merge(S,on=["reef","day"])
    bad=(D.dev-D.ref).abs()>.75; fr=D.assign(bad=bad).groupby(["file","b"]).bad.first().groupby("file").mean()
    drift=((D.reef=="myrmidon_reef")&(D.site=="Weather Station"))|(D.site=="RIBCHS6M"); swap=(D.reef=="rib_reef")&D.site.isin(["RIBFL1","RIBSL1"])&D.day.between("2024-02-01","2024-06-30"); spike=(D.reef=="davies_reef")&(D.site=="Weather Station")&(D.depth>=15)&D.day.between("2021-02-28","2021-03-01")
    D["kept"]=~bad&(D.file.map(fr)<=.25)&~swap&~spike&~drift; return D.rename(columns={"site":"series"})
if __name__=="__main__":
    with ProcessPoolExecutor(6) as ex: N=pd.concat(ex.map(new,NEW),ignore_index=True)
    P=old(); print(P.columns.tolist()); mm=pd.read_pickle(R+"/outputs/exp39/daily.pkl").groupby("reef").MMM.first(); P["MMM"]=P.reef.map(mm)
    A=pd.concat([N.assign(kept=True),P],ignore_index=True)[["reef","series","file","depth","day","T","Tn","n","CRW_SST","CRW_DHW","MMM","kept"]]; A["hs"]=A.CRW_SST-A.MMM; A["summer"]=A.day.dt.year+(A.day.dt.month>=7); A.to_pickle(O+"series_daily.pkl")
    K=A[A.kept]; print(len(K)); D=pd.read_pickle(R+"/outputs/exp39/daily.pkl"); c=K.groupby(["reef","depth","day"])["T"].mean().rename("T2").reset_index().merge(D[["reef","depth","day","T"]],on=["reef","depth","day"],how="outer",indicator=True); c=c[c.reef.isin(K.reef.unique())]; print(c._merge.value_counts().to_dict(),"max abs diff",(c["T2"]-c["T"]).abs().quantile([.5,.99,1]).to_dict())
    h=K[K.day.dt.month.isin([12,1,2,3,4])&((K.depth<=6)|(K.depth>=15))]; print(h.groupby(["reef","series"]).agg(z0=("depth","min"),z1=("depth","max"),n=("T","size"),s=("summer","nunique"),a=("summer","min"),b=("summer","max")).to_string())
