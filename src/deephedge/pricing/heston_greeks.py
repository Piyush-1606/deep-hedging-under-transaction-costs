"""Analytic Heston call Greeks using composite little-trap Fourier panels.

The upper limit follows the normalized characteristic-function tail, rather
than a fixed cap. Fourier coefficients are shared across every x value with
the same (tau,v); cosine/sine matrix projections evaluate the state grid.
"""
from __future__ import annotations

import numpy as np

from deephedge.pricing.heston_fourier import (
    DEFAULT_MAX_U,
    fourier_call_greeks,
    little_trap_coeff as _coeff,
)


def heston_greeks(tau,s,v,K,alpha,b,rho,sigma,*,order=None,u_max=None,
                  chunk_size=32,panel_width=4.0,max_u=DEFAULT_MAX_U):
    """Return ``(dU/ds, dU/dv)`` for broadcastable arrays.

    ``order`` is the Gauss-Legendre order per composite panel (default 8),
    retained as an alias for compatibility with the former API. ``u_max``
    requests a finite-cutoff diagnostic evaluation. Without it, the shared
    Fourier routine expands the range until price and both sensitivities meet
    its documented absolute-plus-relative convergence criteria. Inputs are
    grouped by identical (tau,v), and x projection is chunked.
    """
    tau,s,v=np.broadcast_arrays(np.asarray(tau,float),np.asarray(s,float),np.asarray(v,float))
    shape=tau.shape; tf=tau.ravel(); sf=s.ravel(); vf=v.ravel()
    if np.any(tf<=0) or np.any(sf<=0) or np.any(vf<0):
        raise ValueError("require tau,s > 0 and v >= 0")
    ds=np.empty_like(tf); dv=np.empty_like(tf)
    pairs=np.column_stack((tf,vf))
    unique,inverse=np.unique(pairs,axis=0,return_inverse=True)
    for group,(tt,vv) in enumerate(unique):
        idx=np.flatnonzero(inverse==group)
        x=np.log(sf[idx]/K)
        _,delta_s,delta_v,_=fourier_call_greeks(
            float(tt),x,float(vv),K,alpha,b,rho,sigma,
            u_max=u_max,max_u=max_u,panel_order=8 if order is None else int(order),
            panel_width=panel_width,x_chunk=chunk_size,
        )
        ds[idx]=delta_s; dv[idx]=delta_v
    return ds.reshape(shape),dv.reshape(shape)


def heston_delta_s(tau,s,v,K,alpha,b,rho,sigma,**kwargs):
    """Stock delta P1 of a zero-rate European call."""
    return heston_greeks(tau,s,v,K,alpha,b,rho,sigma,**kwargs)[0]


def heston_delta_v(tau,s,v,K,alpha,b,rho,sigma,**kwargs):
    """Derivative of the zero-rate European call price with respect to v."""
    return heston_greeks(tau,s,v,K,alpha,b,rho,sigma,**kwargs)[1]
