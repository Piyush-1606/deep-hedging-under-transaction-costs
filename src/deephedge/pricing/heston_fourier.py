"""Shared little-trap Heston Fourier kernel with error-checked panel tails.

The CF envelope estimates a useful starting range; it is not an integration
error bound. Automatic calls extend the composite Gauss--Legendre integral
and require successive estimates of price and both analytic sensitivities to
agree. Explicit ``u_max`` calls intentionally remain finite-cutoff diagnostic
evaluations.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np


DEFAULT_MAX_U = 5.0e6
DEFAULT_MAX_EXPANSIONS = 8
DEFAULT_CF_TOL = 1.0e-12
# Price is in spot-price units; delta_s is dimensionless; delta_v is per unit
# instantaneous variance. The absolute floors prevent relative-only tests
# accepting near-zero outputs. They are engineering tolerances chosen above
# the observed adaptive-quad and panel-rule residuals in Phase A; they are not
# confidence bounds. The larger delta_v floor reflects its per-variance units.
# Relative checks scale with the larger successive estimate.
DEFAULT_ABS_TOL = {"price": 1.0e-8, "delta_s": 1.0e-8, "delta_v": 1.0e-6}
DEFAULT_REL_TOL = 1.0e-7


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


def _cf_envelope(us, tau, v, alpha, b, rho, sigma):
    us=np.asarray(us,dtype=np.float64)
    c1,d1=little_trap_coeff(us-1j,np.full_like(us,tau),alpha,b,rho,sigma)
    c2,d2=little_trap_coeff(us.astype(np.complex128),np.full_like(us,tau),alpha,b,rho,sigma)
    cm,dm=little_trap_coeff(np.array([-1j]),np.array([tau]),alpha,b,rho,sigma)
    m1=np.exp(np.real(c1-cm[0]+(d1-dm[0])*v))
    m2=np.exp(np.real(c2+d2*v))
    return np.maximum(m1,m2)


def _asymptotic_cutoff_estimate(tau, alpha, b, rho, sigma, tol):
    """Estimate U from exp(-gamma U), gamma=alpha*b*sqrt(1-rho^2)*tau/sigma.

    This leading asymptotic estimate controls the scan scale only. It is not
    used as a tail-error bound and is augmented by direct CF-envelope scans.
    Degenerate zero-rate cases return infinity so the configured search limit
    controls the scan and failure remains explicit.
    """
    if sigma <= 0 or b <= 0 or abs(rho) >= 1:
        return np.inf
    gamma=alpha*b*np.sqrt(max(0.0,1.0-rho*rho))*tau/sigma
    if gamma <= 0 or not np.isfinite(gamma):
        return np.inf
    return float(-np.log(tol)/gamma)


def damping_cutoff(tau,v,alpha,b,rho,sigma,*,tol=DEFAULT_CF_TOL,
                   max_u=DEFAULT_MAX_U,points=4096):
    """Return a persistent sampled CF-envelope crossing.

    This cutoff is a starting-range diagnostic, not the acceptance criterion
    for automatic price/Greek integration. The geometric scan extends to
    ``max_u`` and checks both the normalized shifted and unshifted CFs.
    """
    if tau<=0 or v<0 or alpha<=0 or b<0 or sigma<0 or not -1<=rho<=1:
        raise ValueError("invalid Heston parameters for cutoff search")
    if tol<=0 or tol>=1 or max_u<=1e-5 or points<2:
        raise ValueError("tol, max_u, and points must be positive and points >= 2")
    # The asymptotic estimate is used to ensure the scan spans the expected
    # decay scale when it fits within the explicit maximum.
    predicted=_asymptotic_cutoff_estimate(tau,alpha,b,rho,sigma,tol)
    # Search somewhat beyond the leading asymptotic estimate to allow for
    # finite-frequency prefactors. Positive v may cross much earlier because
    # the direct envelope scan includes its additional D*v damping.
    scan_max=(float(max_u) if not np.isfinite(predicted) else
              min(float(max_u),max(1.0e4,4.0*predicted)))
    us=np.geomspace(1e-5,scan_max,points)
    envelope=_cf_envelope(us,tau,v,alpha,b,rho,sigma)
    suffix=np.maximum.accumulate(envelope[::-1])[::-1]
    candidates=np.flatnonzero(suffix<tol)
    if not candidates.size:
        raise RuntimeError(
            f"CF envelope did not remain below {tol:g} by U={scan_max:g}; "
            f"sampled minimum={envelope.min():.4g}; asymptotic U estimate="
            f"{predicted:.6g}"
        )
    return float(us[candidates[0]])


def _initial_cutoff(tau,v,alpha,b,rho,sigma,*,tol,max_u):
    """Choose a starting range; failure of the CF scan is not fatal.

    The geometric envelope crossing is preferred. If it is not observed by
    the maximum, the leading asymptotic estimate supplies the start and the
    integral convergence checks decide whether that range is adequate.
    """
    predicted=_asymptotic_cutoff_estimate(tau,alpha,b,rho,sigma,tol)
    try:
        crossing=damping_cutoff(tau,v,alpha,b,rho,sigma,tol=tol,max_u=max_u)
        # The leading rate gives a conservative scale for the zero-v tail;
        # the observed envelope can justify an earlier start when v adds
        # damping. Subsequent integral comparisons decide acceptance.
        return min(crossing,predicted) if np.isfinite(predicted) else crossing
    except RuntimeError:
        if not np.isfinite(predicted):
            return min(float(max_u),1.0e4)
        return min(float(max_u),max(1.0e3,predicted))


def _integrate_panel_range(tau,x,v,K,alpha,b,rho,sigma,lo,hi,*,
                           panel_order,panel_width,panel_chunk,x_chunk,accum):
    """Add composite panel integrals on [lo,hi] to four accumulators."""
    if hi<=lo:
        return
    xmax=float(np.max(np.abs(x),initial=0.0))
    width=min(float(panel_width),np.pi/(2*xmax)) if xmax>0 else float(panel_width)
    if width<=0:
        raise ValueError("panel width must be positive")
    # Shell endpoints may cut the first or last nominal panel. Integrating
    # only the requested subinterval preserves reuse without exceeding max_u.
    first=int(np.floor(lo/width)); last=int(np.ceil(hi/width))
    q,w=legendre_rule(int(panel_order))
    cm,dm=little_trap_coeff(np.array([-1j]),np.array([tau]),alpha,b,rho,sigma)
    cm,dm=cm[0],dm[0]
    for p0 in range(first,last,panel_chunk):
        p=np.arange(p0,min(p0+panel_chunk,last),dtype=np.float64)
        plo=np.maximum(p*width,lo); phi=np.minimum((p+1)*width,hi)
        half=(phi-plo)/2; mid=(phi+plo)/2
        u=(mid[:,None]+half[:,None]*q[None,:]).reshape(-1)
        weights=(half[:,None]*w[None,:]).reshape(-1)
        c1,d1=little_trap_coeff(u-1j,np.full_like(u,tau),alpha,b,rho,sigma)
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


def _outputs_from_accum(accum,x,K):
    p1=.5+accum[0]/np.pi; p2=.5+accum[1]/np.pi
    p1v=accum[2]/np.pi; p2v=accum[3]/np.pi
    spot=K*np.exp(x)
    return spot*p1-K*p2,p1,spot*p1v-K*p2v


def _convergence_differences(previous,current,abs_tols,rel_tol):
    names=("price","delta_s","delta_v")
    differences={name:float(np.max(np.abs(a-b),initial=0.0))
                 for name,a,b in zip(names,previous,current)}
    limits={name:float(abs_tols[name]+rel_tol*max(
        float(np.max(np.abs(a),initial=0.0)),float(np.max(np.abs(b),initial=0.0))))
        for name,a,b in zip(names,previous,current)}
    failed=[name for name in names if differences[name]>limits[name]]
    return differences,limits,failed


def fourier_call_greeks(tau,x,v,K,alpha,b,rho,sigma,*,u_max=None,
                        max_u=DEFAULT_MAX_U,tol=DEFAULT_CF_TOL,panel_order=8,
                        panel_width=4.0,panel_chunk=512,x_chunk=32,
                        max_expansions=DEFAULT_MAX_EXPANSIONS,
                        abs_tolerances=None,rel_tolerance=DEFAULT_REL_TOL):
    """Return price, stock delta and variance derivative for log-moneyness x.

    Automatic integration starts from the parameter-aware asymptotic cutoff,
    optionally reduced when the persistent CF scan shows added variance
    damping, then expands by 1.5. It adds only new frequency panels and
    accepts only when price (spot-price units), stock delta (dimensionless),
    and variance derivative (per variance unit) all pass
    ``abs_tol + rel_tol * max(abs(successive estimates))``. Defaults are
    absolute tolerances 1e-8, 1e-8, 1e-6 respectively and relative tolerance
    1e-7. These are numerical convergence criteria, not rigorous tail bounds.
    The maximum is 5e6 and at most eight expansions are attempted. Failure
    raises with the state, final envelope and per-output changes. Passing
    ``u_max`` bypasses convergence intentionally for diagnostic references.
    Automatic acceptance requires two consecutive expansion comparisons to
    pass all three output criteria, reducing the chance that one oscillatory
    tail cancellation is mistaken for convergence.
    """
    x=np.asarray(x,dtype=np.float64).reshape(-1)
    if tau<=0 or v<0 or K<=0 or not np.isfinite(x).all():
        raise ValueError("invalid tau, x, v, or strike")
    if max_expansions<0 or rel_tolerance<0:
        raise ValueError("max_expansions and rel_tolerance must be nonnegative")
    abs_tols=dict(DEFAULT_ABS_TOL)
    if abs_tolerances is not None:
        abs_tols.update(abs_tolerances)
    if set(abs_tols)!={"price","delta_s","delta_v"} or any(
            not np.isfinite(z) or z<0 for z in abs_tols.values()):
        raise ValueError("abs_tolerances must define nonnegative price, delta_s, delta_v values")

    xmax=float(np.max(np.abs(x),initial=0.0))
    width=min(float(panel_width),np.pi/(2*xmax)) if xmax>0 else float(panel_width)
    if width<=0:
        raise ValueError("panel width must be positive")
    explicit=u_max is not None
    if explicit:
        U=float(u_max)
        if U<=0 or U>max_u:
            raise ValueError("u_max must be positive and no greater than max_u")
        U=float(U)
    else:
        U=_initial_cutoff(tau,v,alpha,b,rho,sigma,tol=tol,max_u=max_u)
        U=min(float(max_u),float(np.ceil(U/width)*width))
    initial_U=float(U)

    accum=np.zeros((4,x.size),dtype=np.float64)
    _integrate_panel_range(tau,x,v,K,alpha,b,rho,sigma,0.,U,
                           panel_order=panel_order,panel_width=width,
                           panel_chunk=panel_chunk,x_chunk=x_chunk,accum=accum)
    outputs=_outputs_from_accum(accum,x,K)
    if explicit:
        return (*outputs,U)

    previous=outputs
    final_envelope=float(_cf_envelope(np.array([U]),tau,v,alpha,b,rho,sigma)[0])
    differences={name:float("inf") for name in ("price","delta_s","delta_v")}
    limits={name:float(abs_tols[name]) for name in differences}
    failed=list(differences)
    consecutive_successes=0
    for expansion in range(1,max_expansions+1):
        next_U=min(float(max_u),max(U+width,U*1.5))
        if next_U<=U:
            break
        _integrate_panel_range(tau,x,v,K,alpha,b,rho,sigma,U,next_U,
                               panel_order=panel_order,panel_width=width,
                               panel_chunk=panel_chunk,x_chunk=x_chunk,accum=accum)
        current=_outputs_from_accum(accum,x,K)
        differences,limits,failed=_convergence_differences(previous,current,abs_tols,rel_tolerance)
        U=next_U
        final_envelope=float(_cf_envelope(np.array([U]),tau,v,alpha,b,rho,sigma)[0])
        if not failed:
            consecutive_successes+=1
            if consecutive_successes>=2:
                return (*current,U)
        else:
            consecutive_successes=0
        previous=current
        if U>=max_u:
            break
    raise RuntimeError(
        "Heston Fourier integration did not converge: "
        f"failed outputs={failed}; differences={differences}; limits={limits if 'limits' in locals() else {}}; "
        f"consecutive_successes={consecutive_successes}/2; "
        f"parameters=(alpha={alpha}, b={b}, rho={rho}, sigma={sigma}); "
        f"tau={tau}, v={v}, initial_U={initial_U:g}, "
        f"final_U={U:g}, max_U={max_u:g}, expansions={max_expansions}, "
        f"CF_envelope={final_envelope:.6g}"
    )
