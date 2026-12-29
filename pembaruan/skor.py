"""Perkiraan skor: cari rata-rata gol kedua tim yang cocok dengan peluang menang-seri-kalah dan odds over/under."""
from math import exp, lgamma, log
import numpy as np
from scipy.optimize import least_squares

K=np.arange(11);LF=np.array([lgamma(k+1) for k in K]);G=np.add.outer(K,K)
def matriks(l,m,r):
    M=np.outer(np.exp(K*np.log(l)-l-LF),np.exp(K*np.log(m)-m-LF));M[0,0]*=max(1-l*m*r,1e-6);M[0,1]*=max(1+l*r,1e-6);M[1,0]*=max(1+m*r,1e-6);M[1,1]*=max(1-r,1e-6);return M/M.sum()
TL,TU=np.tril(np.ones((11,11)),-1),np.triu(np.ones((11,11)),1)
def cari(p,over,garis=2.5):
    g=G>garis
    def f(q):
        M=matriks(exp(q[0]),exp(q[1]),q[2]);return[(M*TL).sum()-p[0],(M*TU).sum()-p[2],(M*g).sum()-over,.02*(q[2]+.05)]
    r=least_squares(f,[log(1.5),log(1.2),-.05],bounds=([-3,-3,-.25],[2,2,.25]));return matriks(exp(r.x[0]),exp(r.x[1]),r.x[2]),np.abs(r.fun[:3]).max(),[round(exp(r.x[0]),3),round(exp(r.x[1]),3),round(float(r.x[2]),3)]


def ringkas(p, over, garis):
    """Skor paling mungkin, peluang lebih dari 2,5 gol, dan peluang kedua tim mencetak gol."""
    M, galat, lm = cari(p, over, garis)
    if galat > .03:
        return None
    i, j = np.unravel_index(M.argmax(), M.shape)
    q = lambda v: int(round(100 * float(v)))
    return dict(o25=round(float(M[G > 2.5].sum()), 4), lm=lm, skor=f'{i}-{j}', ps=q(M[i, j]), over=q(M[G > 2.5].sum()), over15=q(M[G > 1.5].sum()), over35=q(M[G > 3.5].sum()), btts=q(M[1:, 1:].sum()))
