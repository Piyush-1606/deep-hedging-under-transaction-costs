"""Shared little-trap Heston Fourier kernel with composite Gauss panels."""
from __future__ import annotations

from functools import lru_cache
import numpy as np


def little_trap_coeff(z, tau, alpha, b, rho, sigma):
    """Return little-trap ``C,D`` for arrays of complex arguments ``z``."""
    beta=alpha-1j*rho*sigma*z
    d=np.sqrt(beta*beta+sigma**2*(z*z+1j*z))
    d=np.where(d.real<0,-d,d)
    g=(beta-d)/(beta+d)
    e=np.exp(-d*tau)
    C=alpha*b/sigma**2*((beta-d)*tau-2*(np.log1p(-g*e)-np.log1p(-g)))
    D=(beta-d)/sigma**2*(1-e)/(1-g*e)
    return C,D


@lru_cache(maxsize=16)
def legendre_rule(order):
    return np.polynomial.legendre.leggauss(order)


def damping_cutoff(tau,v,alpha,b,rho,sigma,*,tol=1e-12,max_u=1e6,points=4096):
    """Geometric scan for the first persistent CF damping crossing.

    Both P1's normalized shifted CF and P2's CF are checked. The returned
    cutoff is a sampled crossing; if neither stays below ``tol`` by max_u, an
    error is raised rather than silently truncating the integral.
    """
    us=np.geomspace(1e-5,max_u,points)
    c1,d1=little_trap_coeff(us-1j,np.full_like(us,tau),alpha,b,rho,sigma)
    c2,d2=little_trap_coeff(us,np.full_like(us,tau),alpha,b,rho,sigma)
    cm,dm=little_trap_coeff(np.array([-1j]),np.array([tau]),alpha,b,rho,sigma)
    m1=np.exp(np.real(c1-cm[0]+(d1-dm[0])*v))
    m2=np.exp(np.real(c2+d2*v))
    envelope=np.maximum(m1,m2)
    suffix=np.maximum.accumulate(envelope[::-1])[::-1]
    candidates=np.flatnonzero(suffix<tol)
    if not candidates.size:
        raise RuntimeError(f"CF magnitude did not remain below {tol:g} by U={max_u:g}; sampled minimum={envelope.min():.4g}")
    return float(us[candidates[0]])


def fourier_call_greeks(tau,x,v,K,alpha,b,rho,sigma,*,u_max=None,
                        max_u=1e6,tol=1e-12,panel_order=8,panel_width=4.0,
                        panel_chunk=512,x_chunk=32):
    """Return price, dU/ds and dU/dv for log-moneyness values ``x``.

    CF coefficients are evaluated once per Fourier node for the shared
    (tau,v). Composite panels use width <=4; x oscillation may further reduce
    width to pi/(2*max(abs(x))). x values are projected with cosine/sine
    matrix products in chunks to bound memory.
    """
    x=np.asarray(x,dtype=np.float64).reshape(-1)
    if tau<=0 or v<0 or K<=0 or not np.isfinite(x).all():
        raise ValueError("invalid tau, x, v, or strike")
    U=float(u_max) if u_max is not None else damping_cutoff(tau,v,alpha,b,rho,sigma,tol=tol,max_u=max_u)
    if U<=0 or U>max_u: raise ValueError("u_max must be positive and no greater than max_u")
    xmax=float(np.max(np.abs(x),initial=0.0))
    width=min(float(panel_width),np.pi/(2*xmax)) if xmax>0 else float(panel_width)
    if width<=0: raise ValueError("panel width must be positive")
    n_panels=int(np.ceil(U/width))
    q,w=legendre_rule(int(panel_order))
    cm,dm=little_trap_coeff(np.array([-1j]),np.array([tau]),alpha,b,rho,sigma)
    cm,dm=cm[0],dm[0]
    spot=K*np.exp(x)
    accum=np.zeros((4,x.size),dtype=np.float64)
    for p0 in range(0,n_panels,panel_chunk):
        p=np.arange(p0,min(p0+panel_chunk,n_panels),dtype=np.float64)
        lo=p*width; hi=np.minimum((p+1)*width,U)
        half=(hi-lo)/2; mid=(hi+lo)/2
        u=(mid[:,None]+half[:,None]*q[None,:]).reshape(-1)
        weights=(half[:,None]*w[None,:]).reshape(-1)
        z1=u-1j
        c1,d1=little_trap_coeff(z1,np.full_like(u,tau),alpha,b,rho,sigma)
        c2,d2=little_trap_coeff(u.astype(np.complex128),np.full_like(u,tau),alpha,b,rho,sigma)
        a1=np.exp(c1-cm+(d1-dm)*v)/(1j*u)
        a2=np.exp(c2+d2*v)/(1j*u)
        av1=a1*(d1-dm); av2=a2*d2
        for xs in range(0,x.size,x_chunk):
            xe=min(xs+x_chunk,x.size); xx=x[xs:xe]
            phase=xx[:,None]*u[None,:]
            co=np.cos(phase); si=np.sin(phase)
            weighted=weights[None,:]
            accum[0,xs:xe]+=((a1.real[None,:]*co-a1.imag[None,:]*si)*weighted).sum(axis=1)
            accum[1,xs:xe]+=((a2.real[None,:]*co-a2.imag[None,:]*si)*weighted).sum(axis=1)
            accum[2,xs:xe]+=((av1.real[None,:]*co-av1.imag[None,:]*si)*weighted).sum(axis=1)
            accum[3,xs:xe]+=((av2.real[None,:]*co-av2.imag[None,:]*si)*weighted).sum(axis=1)
    p1=.5+accum[0]/np.pi; p2=.5+accum[1]/np.pi
    p1v=accum[2]/np.pi; p2v=accum[3]/np.pi
    price=spot*p1-K*p2
    delta_v=spot*p1v-K*p2v
    return price,p1,delta_v,U
