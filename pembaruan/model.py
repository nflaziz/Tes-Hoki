"""Model Elo dan Dixon-Coles untuk peluang menang, seri, dan kalah."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
K=np.arange(11)
def fit_dc(tr,date,teams,xi,lam,new,x0=None):
    # Dixon-Coles berbobot waktu; ridge menarik tim minim data ke prior
    ix={t:i for i,t in enumerate(teams)}; n=len(teams)
    h=tr.home.map(ix).values;a=tr.away.map(ix).values;x=tr.hg.values.astype(float);y=tr.ag.values.astype(float)
    w=np.exp(-xi*(date-tr.date).dt.days.values)
    pr=np.array([-.2 if t in new else 0. for t in teams])
    m00,m01,m10,m11=[(x==i)&(y==j) for i,j in((0,0),(0,1),(1,0),(1,1))]
    def f(p):
        at,de=p[:n],p[n:2*n];mu,ha,r=p[2*n:]
        l=np.exp(mu+ha+at[h]-de[a]);m=np.exp(mu+at[a]-de[h])
        t=np.ones(len(x));t[m00]=1-l[m00]*m[m00]*r;t[m01]=1+l[m01]*r;t[m10]=1+m[m10]*r;t[m11]=1-r
        t=np.maximum(t,1e-6)
        v=-(w*(x*np.log(l)-l+y*np.log(m)-m+np.log(t))).sum()+lam*((at-pr)**2+(de-pr)**2).sum()
        gl=x-l;gm=y-m;gr=np.zeros(len(x))
        q=l*m*r/t;gl=gl-q*m00;gm=gm-q*m00;gr-=l*m/t*m00
        gl=gl+l*r/t*m01;gr+=l/t*m01
        gm=gm+m*r/t*m10;gr+=m/t*m10;gr-=1/t*m11
        gl=gl*w;gm=gm*w;g=np.zeros_like(p)
        g[:n]=-(np.bincount(h,gl,n)+np.bincount(a,gm,n))+2*lam*(at-pr)
        g[n:2*n]=(np.bincount(a,gl,n)+np.bincount(h,gm,n))+2*lam*(de-pr)
        g[2*n:]=-(gl+gm).sum(),-gl.sum(),-(w*gr).sum()
        return v,g
    if x0 is None:x0=np.r_[np.zeros(2*n),.2,.2,-.05]
    o=minimize(f,x0,jac=True,method='L-BFGS-B',bounds=[(None,None)]*(2*n+2)+[(-.2,.2)])
    return ix,o.x
def dc_prob(ix,p,h,a):
    n=len(ix);mu,ha,r=p[2*n:];i,j=ix[h],ix[a]
    l=np.exp(mu+ha+p[i]-p[n+j]);m=np.exp(mu+p[j]-p[n+i])
    M=np.outer(poisson.pmf(K,l),poisson.pmf(K,m))
    M[0,0]*=1-l*m*r;M[0,1]*=1+l*r;M[1,0]*=1+m*r;M[1,1]*=1-r;M/=M.sum()
    return np.tril(M,-1).sum(),np.trace(M),np.triu(M,1).sum()
def roster(d): return {s:set(g.home) for s,g in d.groupby('season')}
def walk_dc(d,seasons,xi,lam):
    ro=roster(d);ss=sorted(ro);p=d.dropna(subset=['hg','ag']);out=[]
    for s in seasons:
        new=ro[s]-ro[ss[ss.index(s)-1]];x0=None;prev=None
        for date,g in p[p.season==s].groupby('date'):
            tr=p[(p.date<date)&(p.date>=date-pd.Timedelta(days=365*4))]
            teams=sorted(set(tr.home)|set(tr.away)|ro[s])
            if teams!=prev:x0=None
            ix,x0=fit_dc(tr,date,teams,xi,lam,new,x0);prev=teams
            out+=[(r.Index,*dc_prob(ix,x0,r.home,r.away)) for r in g.itertuples()]
    return pd.DataFrame(out,columns=['i','H','D','A']).set_index('i').sort_index()
def elo(d,k,hfa,reg):
    # selisih Elo sebelum laga; tim promosi mulai dari rata-rata tim yang digantikan
    ro=roster(d);ss=sorted(ro);R={};out={};cur=None
    for r in d.itertuples():
        if r.season!=cur:
            i=ss.index(r.season)
            if i==0:R={t:1500. for t in ro[r.season]}
            else:
                R={t:1500+(1-reg)*(v-1500) for t,v in R.items()};old=ro[ss[i-1]]-ro[r.season];base=np.mean([R[t] for t in old])
                R={t:R.get(t,base) if t in ro[ss[i-1]] else base for t in ro[r.season]}
            cur=r.season
        dr=R[r.home]-R[r.away]+hfa;out[r.Index]=dr
        if r.hg==r.hg:
            e=1/(1+10**(-dr/400));s=1. if r.hg>r.ag else .5 if r.hg==r.ag else 0.
            c=k*np.log1p(abs(r.hg-r.ag))/np.log(2) if r.hg!=r.ag else k
            R[r.home]+=c*(s-e);R[r.away]-=c*(s-e)
    return pd.Series(out),R
def res(d): return np.where(d.hg>d.ag,0,np.where(d.hg==d.ag,1,2))
def ll(P,y): return -np.log(np.asarray(P)[np.arange(len(y)),y])
