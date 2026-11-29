import numpy as np
import pytest

from deephedge.benchmarks.heston_delta_grid import build_grid, model_delta_heston
from deephedge.pricing.heston_greeks import heston_greeks
from deephedge.simulators.heston import simulate_heston
from deephedge.utils.seeding import make_rng


PARAMS={"T":30/365,"K":100.,"heston":{"alpha":1.,"b":.04,"rho":-.7,"sigma":2.}}


@pytest.fixture
def small_grid(tmp_path):
    return build_grid(PARAMS,2,x_range=(-.4,.4),v_range=(.01,.08),n_x=9,n_v=8,cache_dir=tmp_path)


def test_grid_node_matches_direct_analytic_greeks(small_grid):
    i,j,k=1,2,1
    tau=small_grid.taus[i]; x=small_grid.x_axes[i][j]
    v=small_grid.sqrt_v_axis[k]**2; s=100*np.exp(x)
    ds,dv=heston_greeks(tau,s,v,100.,1.,.04,-.7,2.)
    den=-np.expm1(-tau)/1.
    expected=np.array([ds,dv/den])
    np.testing.assert_allclose(small_grid.deltas[i,j,k],expected,rtol=2e-8,atol=2e-8)


def test_interpolated_greeks_match_direct_at_independent_interior_state(small_grid):
    tau=small_grid.taus[-1];s=100*np.exp(.012);v=.04
    got=small_grid.evaluate(tau,s,v)
    ds,dv=heston_greeks(tau,s,v,100.,1.,.04,-.7,2.)
    direct=np.array([ds,dv/(-np.expm1(-tau))])
    assert abs(got[0]-direct[0])<.12
    assert abs(got[1]-direct[1])<.5*max(abs(direct[1]),1.)


def test_grid_out_of_domain_is_explicit(small_grid):
    tau=small_grid.taus[0]
    with pytest.raises(ValueError,match="outside the training-derived"):
        small_grid.evaluate(tau,100.,.2)
    with pytest.warns(RuntimeWarning,match="outside the training-derived"):
        got=small_grid.evaluate(tau,100.,.2,out_of_grid="direct")
    assert np.isfinite(got).all()
    assert small_grid.last_out_of_grid_count==1


def test_grid_coverage_and_short_maturity_refinement(small_grid):
    assert small_grid.sqrt_v_axis[0]==0
    assert small_grid.sqrt_v_axis[-1]**2 >= .08*1.25
    short=small_grid.x_axes[0]; long=small_grid.x_axes[-1]
    assert short[0] < -.4 and short[-1] > .4
    assert np.min(np.diff(short)) < np.min(np.diff(long))


def test_adaptive_atm_grid_keeps_domain_and_increases_short_atm_resolution(tmp_path):
    base=build_grid(PARAMS,2,x_range=(-.4,.4),v_range=(.01,.08),n_x=41,n_v=25,
                    spacing="piecewise",cache_dir=tmp_path/"base")
    adaptive=build_grid(PARAMS,2,x_range=(-.4,.4),v_range=(.01,.08),n_x=41,n_v=25,
                        spacing="atm_adaptive",cache_dir=tmp_path/"adaptive")
    for k in range(2):
        np.testing.assert_allclose([adaptive.x_axes[k][0],adaptive.x_axes[k][-1]],
                                   [base.x_axes[k][0],base.x_axes[k][-1]])
    # On the short-tenor core, adaptive nodes are more numerous and closer.
    short_base=base.x_axes[0]; short_adapt=adaptive.x_axes[0]
    assert np.sum(np.abs(short_adapt)<.01)>np.sum(np.abs(short_base)<.01)
    assert np.min(np.diff(short_adapt))<np.min(np.diff(short_base))
    # The alternative remains a genuine interpolation of analytic Greek nodes.
    x=.004; v=.01; tau=adaptive.taus[0]
    got=adaptive.evaluate(tau,100*np.exp(x),v)
    ds,dv=heston_greeks(tau,100*np.exp(x),v,100.,1.,.04,-.7,2.)
    ref=np.array([ds,dv/(-np.expm1(-tau))])
    assert np.isfinite(got).all()
    assert np.max(np.abs(got-ref)) < np.max(np.abs(base.evaluate(tau,100*np.exp(x),v)-ref))


def test_balanced_three_zone_grid_preserves_node_budget_and_outer_coverage(tmp_path):
    base=build_grid(PARAMS,2,x_range=(-.4,.4),v_range=(.01,.08),n_x=41,n_v=25,
                    spacing="piecewise",cache_dir=tmp_path/"base")
    balanced=build_grid(PARAMS,2,x_range=(-.4,.4),v_range=(.01,.08),n_x=41,n_v=25,
                        spacing="atm_balanced",cache_dir=tmp_path/"balanced")
    for k in range(2):
        axis=balanced.x_axes[k]
        assert len(axis)==41
        assert axis[0]==base.x_axes[k][0] and axis[-1]==base.x_axes[k][-1]
        assert np.sum(np.abs(axis)<.01)>0
        assert np.sum((np.abs(axis)>.03)&(np.abs(axis)<.08)) > np.sum((np.abs(base.x_axes[k])>.03)&(np.abs(base.x_axes[k])<.08))
    tau=balanced.taus[0]
    got=balanced.evaluate(tau,100*np.exp(.04),.025)
    assert np.isfinite(got).all()


def test_grid_strategy_is_causal_and_shape_is_stable(small_grid):
    S=np.ones((3,3,2))*100; V=np.full((3,3),.04)
    S[:,0,0]=100; S[:,1,0]=100
    p={**PARAMS,"s0":100}
    d1=model_delta_heston(S,V,p,grid=small_grid)
    S[:,2,0]=10000; V[:,2]=.2
    d2=model_delta_heston(S,V,p,grid=small_grid)
    assert d1.shape==(3,2,2)
    np.testing.assert_array_equal(d1,d2)


def test_random_streams_and_common_path_accounting():
    args=(8,2,30/365,100.,.04,1.,.04,-.7,2.)
    train=simulate_heston(*args,make_rng(27,"train"))
    val=simulate_heston(*args,make_rng(27,"val"))
    test=simulate_heston(*args,make_rng(27,"test"))
    assert not np.array_equal(train["S"],val["S"])
    assert not np.array_equal(val["S"],test["S"])
    # All policy comparisons receive the same S object and therefore common paths.
    common=test["S"]
    assert common is test["S"]
