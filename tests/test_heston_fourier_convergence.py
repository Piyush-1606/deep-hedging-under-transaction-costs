"""Regression tests for error-controlled Heston Fourier tail integration."""
import numpy as np
import pytest

import deephedge.pricing.heston_fourier as fourier
import deephedge.pricing.heston_exact as exact_module
import deephedge.pricing.heston_greeks as greek_module
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.pricing.heston_greeks import heston_greeks


ALPHA_LOWER = (0.5, 0.04, -0.70, 2.0)
BASELINE = (1.0, 0.04, -0.70, 2.0)


@pytest.mark.slow
def test_original_alpha_lower_zero_variance_state_converges_against_larger_cutoff():
    tau=1/365; s=K=100.0
    price,delta_s,delta_v,U=fourier.fourier_call_greeks(
        tau,[0.0],0.0,K,*ALPHA_LOWER
    )
    assert np.isfinite([price[0],delta_s[0],delta_v[0],U]).all()
    assert U>1.4e6
    # Independently extend beyond the accepted cutoff. This is a numerical
    # reference, not a proof of the infinite-tail error.
    ref=fourier.fourier_call_greeks(
        tau,[0.0],0.0,K,*ALPHA_LOWER,u_max=4.0e6,max_u=4.5e6
    )
    assert abs(price[0]-ref[0][0])<1e-8
    assert abs(delta_s[0]-ref[1][0])<1e-8
    assert abs(delta_v[0]-ref[2][0])<1e-6
    assert abs(heston_call_price(s,K,tau,0.0,*ALPHA_LOWER)-price[0])<1e-12
    ds,dv=heston_greeks(tau,s,0.0,K,*ALPHA_LOWER)
    assert abs(ds-delta_s[0])<1e-12
    assert abs(dv-delta_v[0])<1e-12


@pytest.mark.parametrize("tau,v",[(1/365,1e-4),(1/365,0.005)])
@pytest.mark.slow
def test_positive_variance_short_maturity_converges_all_outputs(tau,v):
    result=fourier.fourier_call_greeks(tau,[0.0],v,100.0,*ALPHA_LOWER)
    price,delta_s,delta_v,U=result
    assert np.isfinite([price[0],delta_s[0],delta_v[0],U]).all()
    # A 20% extension is a separate cutoff estimate for all returned outputs.
    ref=fourier.fourier_call_greeks(
        tau,[0.0],v,100.0,*ALPHA_LOWER,u_max=1.2*U,max_u=5.0e6
    )
    assert abs(price[0]-ref[0][0])<1e-8
    assert abs(delta_s[0]-ref[1][0])<1e-8
    assert abs(delta_v[0]-ref[2][0])<1e-6


@pytest.mark.parametrize("tau,params",[
    (1/365,ALPHA_LOWER),(5/365,ALPHA_LOWER),(15/365,ALPHA_LOWER),
    (30/365,ALPHA_LOWER),(1/365,BASELINE),(1/365,(1.0,.04,-.85,2.0)),
])
@pytest.mark.slow
def test_maturity_and_parameter_regression_states(tau,params):
    out=fourier.fourier_call_greeks(tau,[0.0],0.0,100.0,*params)
    assert np.isfinite([out[0][0],out[1][0],out[2][0],out[3]]).all()
    assert out[3]<fourier.DEFAULT_MAX_U


@pytest.mark.slow
def test_difficult_zero_variance_result_is_stable_to_panel_order_and_width():
    args=(1/365,[0.0],0.0,100.0,*ALPHA_LOWER)
    a=fourier.fourier_call_greeks(*args,u_max=1.7e6,max_u=2e6,
                                  panel_order=8,panel_width=4.0)
    b=fourier.fourier_call_greeks(*args,u_max=1.7e6,max_u=2e6,
                                  panel_order=16,panel_width=4.0)
    c=fourier.fourier_call_greeks(*args,u_max=1.7e6,max_u=2e6,
                                  panel_order=8,panel_width=2.0)
    for ref in (b,c):
        assert abs(a[0][0]-ref[0][0])<1e-8
        assert abs(a[1][0]-ref[1][0])<1e-8
        assert abs(a[2][0]-ref[2][0])<1e-6


def test_variance_greek_failure_cannot_be_hidden_by_converged_price(monkeypatch):
    calls=0
    def fake_integral(tau,x,v,K,alpha,b,rho,sigma,lo,hi,*,accum,**kwargs):
        nonlocal calls
        calls+=1
        if calls==2:
            # At ATM, equal P1/P2 integral increments cancel in price. Change
            # only the variance derivative so the all-output gate must reject.
            accum[2,0]+=1.0

    monkeypatch.setattr(fourier,"damping_cutoff",lambda *a,**k:4.0)
    monkeypatch.setattr(fourier,"_cf_envelope",lambda *a,**k:np.array([1e-20]))
    monkeypatch.setattr(fourier,"_integrate_panel_range",fake_integral)
    with pytest.raises(RuntimeError,match=r"failed outputs=\['delta_v'\]"):
        fourier.fourier_call_greeks(
            0.1,[0.0],0.04,100.0,*BASELINE,max_u=8.0,max_expansions=1
        )


def test_convergence_criterion_uses_absolute_and_relative_scales():
    old=(np.array([0.0]),np.array([0.0]),np.array([100.0]))
    new=(np.array([1e-9]),np.array([1e-9]),np.array([100.000001]))
    _,_,failed=fourier._convergence_differences(
        old,new,fourier.DEFAULT_ABS_TOL,fourier.DEFAULT_REL_TOL
    )
    assert failed==[]
    changed=(new[0],new[1],np.array([100.001]))
    _,_,failed=fourier._convergence_differences(
        old,changed,fourier.DEFAULT_ABS_TOL,fourier.DEFAULT_REL_TOL
    )
    assert failed==["delta_v"]


def test_cf_envelope_is_not_an_acceptance_criterion(monkeypatch):
    monkeypatch.setattr(fourier,"damping_cutoff",lambda *a,**k:(_ for _ in ()).throw(RuntimeError("no crossing")))
    monkeypatch.setattr(fourier,"_asymptotic_cutoff_estimate",lambda *a,**k:4.0)
    monkeypatch.setattr(fourier,"_cf_envelope",lambda *a,**k:np.array([1e-3]))
    monkeypatch.setattr(fourier,"_integrate_panel_range",lambda *a,**k:None)
    # The envelope remains far above 1e-12, but all three integral estimates
    # agree across the extension. Acceptance is based on outputs, not envelope.
    out=fourier.fourier_call_greeks(
        0.1,[0.0],0.04,100.0,*BASELINE,max_u=3000.0,max_expansions=2
    )
    assert out[3]==2250.0


def test_nonconvergence_error_reports_state_cutoffs_and_failed_output():
    with pytest.raises(RuntimeError) as caught:
        fourier.fourier_call_greeks(
            1/365,[0.0],0.0,100.0,*ALPHA_LOWER,
            max_u=1.5e6,max_expansions=0,
        )
    message=str(caught.value)
    for token in ("failed outputs", "delta_s", "delta_v", "alpha=0.5",
                  "tau=", "v=0.0", "initial_U=", "final_U=", "CF_envelope="):
        assert token in message


def test_default_exact_price_and_greeks_share_the_automatic_path(monkeypatch):
    calls=[]
    original=fourier.fourier_call_greeks
    def wrapped(*args,**kwargs):
        calls.append(kwargs.get("u_max"))
        return original(*args,**kwargs)
    monkeypatch.setattr(fourier,"fourier_call_greeks",wrapped)
    monkeypatch.setattr(exact_module,"fourier_call_greeks",wrapped)
    monkeypatch.setattr(greek_module,"fourier_call_greeks",wrapped)
    heston_call_price(100.,100.,30/365,.04,*BASELINE)
    heston_greeks(30/365,100.,.04,100.,*BASELINE)
    assert calls==[None,None]


def _mock_shell_sequence(monkeypatch, variance_increments):
    """Mock initial integral plus successive-shell changes to dU/dv."""
    calls=0
    def fake_integral(tau,x,v,K,alpha,b,rho,sigma,lo,hi,*,accum,**kwargs):
        nonlocal calls
        if calls:
            increment=variance_increments[calls-1]
            accum[2,0]+=increment
        calls+=1
    monkeypatch.setattr(fourier,"damping_cutoff",lambda *a,**k:4.0)
    monkeypatch.setattr(fourier,"_cf_envelope",lambda *a,**k:np.array([1e-3]))
    monkeypatch.setattr(fourier,"_integrate_panel_range",fake_integral)
    return lambda: calls


def test_single_success_then_failure_resets_and_needs_two_new_successes(monkeypatch):
    calls=_mock_shell_sequence(monkeypatch,[0.0,1.0,0.0,0.0])
    out=fourier.fourier_call_greeks(
        0.1,[0.0],0.04,100.0,*BASELINE,max_u=20.0,max_expansions=4
    )
    # Pass, fail (variance derivative), pass, pass: the first pass cannot be
    # carried across the failing comparison.
    assert calls()==5  # initial evaluation plus four expansions
    assert out[3]==20.0


def test_two_consecutive_successful_comparisons_are_accepted(monkeypatch):
    calls=_mock_shell_sequence(monkeypatch,[0.0,0.0])
    out=fourier.fourier_call_greeks(
        0.1,[0.0],0.04,100.0,*BASELINE,max_u=20.0,max_expansions=2
    )
    assert calls()==3
    assert out[3]==12.0


def test_variance_derivative_failure_resets_success_counter(monkeypatch):
    calls=_mock_shell_sequence(monkeypatch,[0.0,1.0,0.0])
    with pytest.raises(RuntimeError,match="consecutive_successes=1/2"):
        fourier.fourier_call_greeks(
            0.1,[0.0],0.04,100.0,*BASELINE,max_u=14.0,max_expansions=3
        )
    assert calls()==4


def test_maximum_expansions_without_two_successes_fails(monkeypatch):
    calls=_mock_shell_sequence(monkeypatch,[0.0,1.0])
    with pytest.raises(RuntimeError,match="consecutive_successes=0/2"):
        fourier.fourier_call_greeks(
            0.1,[0.0],0.04,100.0,*BASELINE,max_u=9.0,max_expansions=2
        )
    assert calls()==3


def test_explicit_umax_remains_a_finite_cutoff_diagnostic(monkeypatch):
    monkeypatch.setattr(fourier,"damping_cutoff",lambda *a,**k:pytest.fail("unexpected cutoff scan"))
    result=fourier.fourier_call_greeks(
        30/365,[0.0],0.04,100.0,*BASELINE,u_max=17.3
    )
    assert result[3]==17.3
    assert np.isfinite([result[0][0],result[1][0],result[2][0]]).all()

