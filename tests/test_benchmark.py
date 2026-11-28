"""Direct Heston Greek benchmark checks; reference integrations are slow."""
import warnings
import numpy as np
import pytest
from scipy.integrate import IntegrationWarning
from deephedge.benchmarks.bs_delta import model_delta_bs
from deephedge.benchmarks.heston_delta_grid import model_delta_heston
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.pricing.heston_greeks import heston_greeks
from deephedge.pricing.heston_fourier import damping_cutoff
from deephedge.simulators.black_scholes import simulate_bs
from deephedge.evaluate import evaluate_strategy
from scipy.stats import norm

P=dict(alpha=1.,b=.04,rho=-.7,sigma=2.)

def test_heston_direct_delta_shape_and_causality():
    S=np.full((4,4,2),100.); V=np.full((4,4),.04)
    p={**P,"T":30/365,"K":100.}
    d=model_delta_heston(S,V,p)
    assert d.shape==(4,3,2) and np.isfinite(d).all()
    S2=S.copy(); V2=V.copy(); S2[:,2:,:]*=1.7; V2[:,2:]+=.03
    d2=model_delta_heston(S2,V2,p)
    np.testing.assert_array_equal(d[:,:2],d2[:,:2])
    assert np.all((d[...,0]>=0)&(d[...,0]<=1))

def test_bs_delta_hand_value_and_hedge_mean():
    S=np.array([[[100.],[100.],[110.]]])
    d=model_delta_bs(S,100.,.2,1.,2)
    np.testing.assert_allclose(d[0,0,0],norm.cdf(.1),rtol=1e-14)
    n=100_000; T=30/365; vol=.3
    paths=simulate_bs(n,30,T,100.,vol,np.random.default_rng(217))
    delta=model_delta_bs(paths,100.,vol,T,30)
    sd=vol*np.sqrt(T); p0=100*norm.cdf(sd/2)-100*norm.cdf(-sd/2)
    payoff=np.maximum(paths[:,-1,0]-100,0)
    out=evaluate_strategy(paths,delta,payoff,p0,0.,.95,.1)
    assert abs(out['mean_pnl'])<=4*out['std_pnl']/np.sqrt(n)

@pytest.mark.slow
def test_analytic_greeks_against_price_differences_groups():
    # Easy regimes: enough states to check the differentiated formula against
    # the independent price API without repeatedly integrating the extreme tail.
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        errors=[]
        for tau in (15/365,30/365):
          for v in (.005,.04,.2):
            for m in (.9,1.,1.1):
              s=100*m; ds,dv=heston_greeks(tau,s,v,100,**P)
              hs=max(s*2e-4,0.01); hv=max(v*0.1,0.001)
              fd_s=(heston_call_price(s+hs,100,tau,v,**P)-heston_call_price(s-hs,100,tau,v,**P))/(2*hs)
              v_lo=max(v-hv,0)
              fd_v=(heston_call_price(s,100,tau,v+hv,**P)-heston_call_price(s,100,tau,v_lo,**P))/(v+hv-v_lo)
              errors.append((tau,v,abs(float(ds)-fd_s),abs(float(dv)-fd_v)))
    for tau in (15/365,30/365):
      for v in (.005,.04,.2):
        group=[e for e in errors if e[:2]==(tau,v)]
        stock=np.array([e[2] for e in group]); variance=np.array([e[3] for e in group])
        print(f'tau={tau:g}, v={v:g}: delta_s mean/max={stock.mean():.4g}/{stock.max():.4g}; delta_v mean/max={variance.mean():.4g}/{variance.max():.4g}')
        assert stock.max()<0.025
        assert variance.max()<3.0

@pytest.mark.slow
def test_greek_quadrature_convergence_and_monotonicity():
    m=np.linspace(.9,1.1,11)
    for tau,v in ((1/365,1e-4),(1/365,.04),(5/365,.005),(30/365,.2)):
        U=damping_cutoff(tau,v,**P)
        a=heston_greeks(tau,100*m,v,100,**P,order=8,u_max=U)
        b=heston_greeks(tau,100*m,v,100,**P,order=16,u_max=U)
        c=heston_greeks(tau,100*m,v,100,**P,order=8,u_max=2*U)
        assert np.max(np.abs(a[0]-b[0]))<1e-8
        assert np.max(np.abs(a[1]-b[1]))<1e-5
        assert np.max(np.abs(a[0]-c[0]))<1e-8
        assert np.max(np.abs(a[1]-c[1]))<1e-5
        # Allow only a few ulps for cancellation when the true tail delta is 0.
        roundoff=8*np.finfo(float).eps
        assert np.all((b[0]>=-roundoff)&(b[0]<=1+roundoff))
        assert np.all(np.diff(b[0])>=-2e-8)
