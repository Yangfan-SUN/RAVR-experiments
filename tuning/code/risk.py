"""Compute exact MSE components on one full grid for every RAVR candidate."""
from protocol import *
from functools import lru_cache
def allocations(L,ids=range(len(RAVR)),ns=NS):
    k0,t0,g0,tau=np.array([RAVR[i] for i in ids]).T[:,:,None]
    factor=(ns[None,:]/N0)**.2
    k=np.maximum(2,np.rint(k0*factor).astype(int))
    N=(ns//k)*k
    T=np.maximum(np.ceil(tau*L).astype(int),np.minimum(np.rint(t0*L*factor**2).astype(int),N//(6*k)))
    g=g0*k
    total=N//k-3*T
    m1=np.maximum(1,np.floor(total/(1+g+g*g)).astype(int))
    m2=np.maximum(1,np.floor(total*g/(1+g+g*g)).astype(int))
    ms=np.stack([m1,m2,total-m1-m2])
    assert (ms>=1).all() and (tau*L<=T).all() and (k*(ms.sum(0)+3*T)==N).all()
    return N,k,T,tau+np.zeros_like(T),ms
def inner(L,T,tau):
    # Mean gains d,c and sum of squared weights of fresh inner-loop signs.
    eta=tau/T
    a=1-L*eta
    r=1-eta
    d=(1-a**T)/(L*tau); c=(1-r**T)/tau
    def series(y):return (1-y**T)/(1-y)
    def convolution(x,y):return (y**T-x**T)/(y-x)
    h2=(T-2*series(a)-2*series(r)+series(a*a)+series(r*r)
        +4*convolution(a,r)-2*convolution(a*a,r)-2*convolution(a,r*r)+convolution(a*a,r*r))/T**2
    assert (h2>0).all()
    return d,c,h2
def coeffs(L,b,a):
    """Last axis holds fast/slow bias coefficients and additive, z^2, z^2*x1^2 variances."""
    N,k,T,tau,ms=a
    d,c,h2=inner(L,T,tau)
    e=(1+b)*c-b
    def w(s,i):return (1-s**np.maximum(0,k-i))/(1-s)/k
    pf,ps=d*w(d,0),e*w(e,0)
    # Fast second moment = U + M*x01^2. Slow variance = A + z^2*(Z + X*x01^2).
    U,M,A,Z,X,slow_bias=0.,1.,0.,0.,0.,1.
    for m in ms:
        u0,m0=U,M
        U,M,A,Z,X,slow_bias=U*pf**2,M*pf**2,A*ps**2,Z*ps**2,X*ps**2,slow_bias*ps**2
        f=2.25*(1-d)**2/m
        s=(1-c)**2/m
        for i in range(int(k.max())):
            wf,ws=w(d,i)**2,w(e,i)**2
            U=U+wf*f
            A=A+ws*4*s
            Z=Z+ws*((s+h2)*u0+h2*2.25/m)
            X=X+ws*(s+h2)*m0
            u0,m0=d*d*u0+f,d*d*m0
    return np.stack([M,slow_bias,U,A,Z,X],axis=-1)
def V(b):return 2.25+4/(1+b)**2
def parts(arr,b,z,x,N):
    bf,bs,f,s,q,r=np.moveaxis(arr,-1,0)
    scale=N/V(b)
    return scale*(bf*x[0]**2+bs*x[1]**2),scale*(f+s),scale*z*z*(q+r*x[0]**2)
def qvalue(arr,b,z,x,N):return sum(parts(arr,b,z,x,N))
def crossed(q,ns,eps=.10,twosided=True):
    bad=(q>1+eps)|((q<1-eps) if twosided else False)
    idx=(bad*np.arange(1,q.shape[-1]+1)).max(axis=-1)
    return np.where(idx==q.shape[-1],np.inf,np.take_along_axis(np.broadcast_to(ns,q.shape),
           np.minimum(q.shape[-1]-1,idx)[...,None],axis=-1)[...,0])
def scalar_hit(q,n,ep,twosided=True):
    v=crossed(q,n,ep,twosided)
    return int(v) if np.isfinite(v) else None
