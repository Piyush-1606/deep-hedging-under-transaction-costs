"""Regression coverage for short-tenor, low-variance Heston Fourier tails."""
import warnings
import numpy as np
import pytest
from scipy.integrate import IntegrationWarning, quad

from deephedge.pricing.heston_exact import heston_call_price
from deephedge.pricing.heston_fourier import (
    damping_cutoff, fourier_call_greeks, little_trap_coeff,
)
from deephedge.pricing.heston_greeks import heston_greeks

P=(1.,.04,-.7,2.)


def _adaptive_panel_price(tau,v,s,K,U,panel_width=100.):
    """Independent adaptive QUADPACK integral over finite frequency panels."""
    alpha,b,rho,sigma=P; x=np.log(s/K)
    cm,dm=little_trap_coeff(np.array([-1j]),np.array([tau]),*P)
    cm,dm=cm[0],dm[0]
    def integrand(u,first):
        z=u-1j if first else complex(u)
        c,d=little_trap_coeff(np.array([z]),np.array([tau]),*P)
        if first:
            a=np.exp(c[0]-cm+(d[0]-dm)*v+1j*u*x)/(1j*u)
        else:
            a=np.exp(c[0]+d[0]*v+1j*u*x)/(1j*u)
        return float(a.real)
    panels=int(np.ceil(U/panel_width))
    edges=np.linspace(1e-12,U,panels+1)
    probs=[]
    for first in (True,False):
        integ=0.
        for lo,hi in zip(edges[:-1],edges[1:]):
            integ+=quad(lambda u:integrand(u,first),lo,hi,
                        epsabs=1e-11,epsrel=1e-11,limit=100)[0]
        probs.append(.5+integ/np.pi)
    return s*probs[0]-K*probs[1]


@pytest.mark.slow
def test_short_low_variance_price_matches_adaptive_panel_reference_without_warnings():
    tau=1/365; v=1e-4; s=100.; K=100.
    U=damping_cutoff(tau,v,*P)
    with warnings.catch_warnings():
        warnings.simplefilter("error",IntegrationWarning)
        reference=_adaptive_panel_price(tau,v,s,K,U)
        actual=heston_call_price(s,K,tau,v,*P)
    doubled=fourier_call_greeks(tau,[0.],v,K,*P,u_max=2*U)[0][0]
    assert abs(actual-reference)<1e-10
    assert abs(actual-0.01205278999335)<2e-10
    assert abs(actual-doubled)<1e-10


@pytest.mark.slow
def test_exact_old_delta_bound_failure_is_fixed_by_tail_selected_panels():
    tau=1/365; v=1e-4; K=100.; m=np.linspace(.9,1.1,11)
    # At the old fixed cutoff, both node orders reproduce the old invalid
    # value: increasing nodes cannot recover the omitted tail.
    coarse=fourier_call_greeks(tau,[np.log(1.04)],v,K,*P,
                               u_max=1200,panel_order=8)[1][0]
    finer=fourier_call_greeks(tau,[np.log(1.04)],v,K,*P,
                              u_max=1200,panel_order=16)[1][0]
    assert coarse>1.0 and finer>1.0
    assert abs(coarse-finer)<1e-8
    delta=heston_greeks(tau,100*m,v,K,*P)[0]
    ulps=8*np.finfo(float).eps
    assert np.all(delta>=-ulps) and np.all(delta<=1+ulps)
    assert np.all(np.diff(delta)>=-2e-8)


@pytest.mark.parametrize("tau,moneyness",[
    (1/365,.9),(1/365,.9333333333333333),(1/365,1.0666666666666667),
    (1/365,1.1),(5/365,.9),(5/365,1.1),(15/365,.9),(15/365,1.1),
])
def test_exact_pricer_regression_states_that_warned_before(tau,moneyness):
    # These short/low-v states (and their +/- 0.02 spot bumps) exhausted the
    # old quad(..., 0, inf, limit=300) subdivision budget.
    v=1e-4; K=100.; s=100*moneyness+.02
    with warnings.catch_warnings():
        warnings.simplefilter("error",IntegrationWarning)
        price=heston_call_price(s,K,tau,v,*P)
    assert np.isfinite(price)
    assert price>=-1e-10
    assert price<=s+1e-10


def test_little_trap_coefficients_have_no_sampled_phase_branch_jump():
    u=np.geomspace(1e-4,1e6,100_000)
    c,d=little_trap_coeff(u-1j,np.full_like(u,1/365),*P)
    phi=np.exp(c+d*1e-4)
    phase=np.unwrap(np.angle(phi))
    assert np.max(np.abs(np.diff(phase)))<.02


@pytest.mark.slow
def test_short_low_variance_greeks_converge_to_multiple_step_finite_differences():
    tau=1/365; v=1e-4; s=K=100.
    delta_s,delta_v=heston_greeks(tau,s,v,K,*P)
    spot_fds=[]
    for h in (.01,.001,.0005,.00025):
        up=heston_call_price(s+h,K,tau,v,*P)
        dn=heston_call_price(s-h,K,tau,v,*P)
        spot_fds.append((up-dn)/(2*h))
    variance_fds=[]
    for h in (1e-4,5e-5,1e-5,5e-6):
        lo=max(0.,v-h); hi=v+h
        up=heston_call_price(s,K,tau,hi,*P)
        dn=heston_call_price(s,K,tau,lo,*P)
        variance_fds.append((up-dn)/(hi-lo))
    assert abs(spot_fds[-1]-float(delta_s))<4e-5
    assert abs(variance_fds[-1]-float(delta_v))/abs(float(delta_v))<3e-5
    # Smaller finite-difference steps approach the analytic values here.
    assert abs(spot_fds[-1]-float(delta_s))<abs(spot_fds[1]-float(delta_s))
    assert abs(variance_fds[-1]-float(delta_v))<abs(variance_fds[1]-float(delta_v))
