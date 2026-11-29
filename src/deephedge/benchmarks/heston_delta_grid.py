"""Maturity-specific Heston delta grids from direct analytic Fourier Greeks.

Each trading maturity has its own 2D grid in log-moneyness and sqrt variance.
The moneyness core narrows with maturity, while outer nodes cover padded
training-pool extrema. ``spacing='piecewise'`` adds logarithmically spaced
low-variance knots before sqrt-spaced larger variances. No Greek is clipped.
Out-of-domain states raise by default; explicit ``warn`` and ``direct`` modes
are available. Grid nodes use ``heston_greeks`` directly, never price
finite-differences. Signed-asinh interpolation is an optional output
coordinate, chiefly to test the highly variable variance-swap holding.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from deephedge.pricing.heston_greeks import heston_greeks


@dataclass
class HestonDeltaGrid:
    taus: np.ndarray
    x_axes: tuple[np.ndarray, ...]
    sqrt_v_axis: np.ndarray
    deltas: np.ndarray  # [tau-index, x, sqrt(v), instrument], raw Greek values
    strikes: tuple[float, ...]
    payoff: str
    params: dict
    transforms: tuple[str, str] = ("raw", "raw")
    transform_scales: np.ndarray | None = None
    last_out_of_grid_count: int = field(default=0, init=False)

    def __post_init__(self):
        if self.transform_scales is None:
            scales=[]
            for it in range(len(self.taus)):
                scales.append([max(float(np.median(np.abs(self.deltas[it,:,:,j]))),1e-8)
                               for j in range(2)])
            self.transform_scales=np.asarray(scales,dtype=float)

    def _interpolator(self, it, j):
        values=self.deltas[it,:,:,j]
        if self.transforms[j]=="asinh":
            values=np.arcsinh(values/self.transform_scales[it,j])
        elif self.transforms[j]!="raw":
            raise ValueError(f"unknown Greek transform {self.transforms[j]!r}")
        return RegularGridInterpolator((self.x_axes[it],self.sqrt_v_axis),values,
                                       method="linear",bounds_error=True)

    def evaluate(self, tau, s, v, *, out_of_grid="raise"):
        """Evaluate on exact trading maturities, without clipping/extrapolation.

        ``out_of_grid`` is ``raise`` (default), ``warn`` (NaNs for outliers),
        or ``direct`` (warn and evaluate those states with Fourier Greeks).
        """
        tau,s,v=np.broadcast_arrays(np.asarray(tau,float),np.asarray(s,float),np.asarray(v,float))
        if np.any(tau<=0) or np.any(s<=0) or np.any(v<0):
            raise ValueError("tau and s must be positive and v nonnegative")
        flat_tau=tau.ravel(); flat_s=s.ravel(); flat_v=v.ravel()
        out=np.full((flat_tau.size,2),np.nan,dtype=float); bad_all=np.zeros(flat_tau.size,bool)
        for it,tt in enumerate(self.taus):
            # Strategies trade at the supplied maturities. There is no hidden
            # maturity extrapolation between date-specific 2D grids.
            mask=np.isclose(flat_tau,tt,rtol=0.,atol=2e-12)
            if not mask.any(): continue
            x=np.log(flat_s[mask]/self.strikes[0]); sv=np.sqrt(flat_v[mask])
            bad=(x<self.x_axes[it][0])|(x>self.x_axes[it][-1])|(sv<self.sqrt_v_axis[0])|(sv>self.sqrt_v_axis[-1])
            positions=np.flatnonzero(mask); bad_all[positions[bad]]=True; good=~bad
            if good.any():
                points=np.column_stack((x[good],sv[good]))
                for j in range(2):
                    z=self._interpolator(it,j)(points)
                    if self.transforms[j]=="asinh": z=self.transform_scales[it,j]*np.sinh(z)
                    out[positions[good],j]=z
        unknown=np.isnan(out).all(axis=1)&~bad_all
        if unknown.any(): raise ValueError("tau is not one of this grid's trading maturities")
        self.last_out_of_grid_count=int(bad_all.sum())
        if bad_all.any():
            msg=f"{int(bad_all.sum())} state(s) outside the training-derived Heston delta grid"
            if out_of_grid=="raise": raise ValueError(msg)
            if out_of_grid not in ("warn","direct"):
                raise ValueError("out_of_grid must be 'raise', 'warn', or 'direct'")
            warnings.warn(msg,RuntimeWarning,stacklevel=2)
            if out_of_grid=="direct":
                direct=np.zeros((bad_all.sum(),2)); tb=flat_tau[bad_all]; sb=flat_s[bad_all]; vb=flat_v[bad_all]
                h=self.params; alpha=h["alpha"]
                strikes=self.strikes
                dlist=[]
                for strike in strikes:
                    ds,dv=heston_greeks(tb,sb,vb,strike,alpha,h["b"],h["rho"],h["sigma"])
                    dlist.append(np.stack((ds,dv/(-np.expm1(-alpha*tb)/alpha)),axis=-1))
                direct=dlist[0] if self.payoff=="call" else (dlist[0]-dlist[1])/(strikes[1]-strikes[0])
                out[bad_all]=direct
        return out.reshape(tau.shape+(2,))


def _params_dict(params):
    h=params.get("heston",params)
    return {k:float(h[k]) for k in ("alpha","b","rho","sigma")}


def _x_axis(n_x, xmin, xmax, tau, b, spacing):
    if spacing=="uniform":
        q=np.sinh(np.linspace(-2.5,2.5,n_x))/np.sinh(2.5)
        scale=max(abs(xmin),abs(xmax),1e-9)
        return q*scale
    if spacing == "atm_balanced":
        # Three zones use the same x-node budget: tight ATM core, a shoulder,
        # and explicit outer tails. Domain edges remain training-derived.
        reach=min(.8*min(abs(xmin),abs(xmax)),3*np.sqrt(max(b,1e-12)*tau)) if xmin<0<xmax else 0.
        core=min(reach,1.5*np.sqrt(max(b,1e-12)*tau))
        if core<=1e-12 or reach<=core:
            return _x_axis(n_x,xmin,xmax,tau,b,"piecewise")
        n_core=max(5,int(.52*n_x));n_core+=1-(n_core%2)
        remaining=n_x-n_core;n_outer=max(1,int(.10*n_x))
        while 2*n_outer>remaining-2:n_outer-=1
        shoulder_total=remaining-2*n_outer
        n_sl=shoulder_total//2;n_sr=shoulder_total-n_sl
        core_nodes=np.linspace(-core,core,n_core)
        shoulder_l=np.linspace(-reach,-core,n_sl+1)[:-1]
        shoulder_r=np.linspace(core,reach,n_sr+1)[1:]
        outer_l=np.linspace(xmin,-reach,n_outer+1)[:-1]
        outer_r=np.linspace(reach,xmax,n_outer+1)[1:]
        nodes=np.r_[outer_l,shoulder_l,core_nodes,shoulder_r,outer_r]
        if len(nodes)!=n_x:raise RuntimeError("atm_balanced node allocation did not preserve n_x")
        return nodes
    if spacing not in ("piecewise", "atm_adaptive"):
        raise ValueError("spacing must be 'uniform', 'piecewise', 'atm_adaptive', or 'atm_balanced'")
    # Validation-driven option: put more of the fixed node budget in a
    # narrower ATM band at short maturities, where the delta changes sharply.
    # Bounds remain the padded training-pool extrema, never validation/test.
    width_scale = 1.5 if spacing == "atm_adaptive" else 3.0
    core=min(width_scale*np.sqrt(max(b,1e-12)*tau),.8*min(abs(xmin),abs(xmax))) if xmin<0<xmax else 0.
    if core<=1e-12: return np.linspace(xmin,xmax,n_x)
    core_fraction = .88 if spacing == "atm_adaptive" else .70
    n_core=max(5,int(core_fraction*n_x)); n_core+=1-(n_core%2)
    n_left=(n_x-n_core)//2; n_right=n_x-n_core-n_left
    center=np.linspace(-core,core,n_core)
    left=np.linspace(xmin,-core,n_left+1)[:-1] if n_left else np.empty(0)
    right=np.linspace(core,xmax,n_right+1)[1:] if n_right else np.empty(0)
    return np.unique(np.r_[left,center,right])


def _variance_axis(n_v,vmax,spacing):
    upper=np.sqrt(vmax)
    if spacing=="uniform": return np.linspace(0.,upper,n_v)
    if spacing not in ("piecewise", "atm_adaptive", "atm_balanced"):
        raise ValueError("spacing must be 'piecewise', 'atm_adaptive', or 'atm_balanced'")
    # Resolve 30 orders of small positive variance before using sqrt spacing.
    n_log=max(6,int(.30*n_v)); n_sqrt=n_v-n_log
    v_break=min(.01,max(vmax*.1,1e-8)); log_nodes=np.geomspace(1e-150,np.sqrt(v_break),n_log)
    sqrt_nodes=np.linspace(np.sqrt(v_break),upper,n_sqrt)
    return np.unique(np.r_[0.,log_nodes,sqrt_nodes])


def build_grid(params,n_steps,*,x_range,v_range,n_x=41,n_v=41,cache_dir="checkpoints/heston_delta_grid",
               spacing="piecewise",transforms=("raw","raw"),method="linear"):
    """Build/load analytic grids using bounds derived from training paths only.

    ``x_range`` and ``v_range`` must come from the training pool. The grid
    pads the stock range by 5% on each side and the training maximum variance
    by 25%; its variance lower bound is zero from the model support, not a
    sample minimum. Maturity is represented by one date-specific 2D grid per
    trading time, avoiding interpolation across the short-tenor boundary.
    ``spacing='atm_adaptive'`` is a validation-selected alternative that
    reallocates x nodes to a narrower, denser ATM band, especially at short
    maturities. ``atm_balanced`` adds near-ATM shoulders and outer-tail nodes
    while preserving the 41-node total. Neither option changes training-only
    domain bounds. ``method`` is
    retained for call compatibility; multilinear interpolation
    is used on the nonuniform axes.
    """
    if n_steps<1 or n_x<5 or n_v<8: raise ValueError("invalid grid dimensions")
    if method!="linear": raise ValueError("only validated linear interpolation is supported")
    T=float(params["T"]); h=_params_dict(params); K=float(params.get("K",params.get("strike",100)))
    payoff=params.get("payoff","call")
    strikes=(K,) if payoff=="call" else (float(params["K1"]),float(params["K2"]))
    if payoff not in ("call","call_spread"): raise ValueError("payoff must be call or call_spread")
    xmin,xmax=map(float,x_range); vmin,vmax=map(float,v_range)
    if xmin>=xmax or vmin<0 or vmax<=vmin: raise ValueError("invalid training state ranges")
    margin=.05*(xmax-xmin); xmin-=margin; xmax+=margin; vmax*=1.25
    taus=np.arange(1,n_steps+1,dtype=float)*T/n_steps
    x_axes=tuple(_x_axis(n_x,xmin,xmax,t,h["b"],spacing) for t in taus)
    sqrt_v=_variance_axis(n_v,vmax,spacing)
    if len(sqrt_v)!=n_v: # unique may collapse only in degenerate ranges
        raise ValueError("variance grid does not have requested node count")
    identity={"h":h,"T":T,"n_steps":n_steps,"strikes":strikes,"payoff":payoff,"train_x":[xmin,xmax],
      "train_vmax":vmax,"n_x":n_x,"n_v":n_v,"spacing":spacing,"method":method}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
    cache=Path(cache_dir);cache.mkdir(parents=True,exist_ok=True);path=cache/f"{key}.npz"
    vals=None
    if path.exists():
        with np.load(path) as z:
            normalized=json.loads(json.dumps(identity,sort_keys=True))
            if json.loads(str(z["identity"]))==normalized: vals=z["deltas"]
    if vals is None:
        vals=np.empty((n_steps,n_x,n_v,2),dtype=np.float64)
        for it,tau in enumerate(taus):
            xs=x_axes[it]
            for iv,sv in enumerate(sqrt_v):
                v=sv*sv
                ds,dv=heston_greeks(tau,K*np.exp(xs),v,strikes[0],h["alpha"],h["b"],h["rho"],h["sigma"])
                den=-np.expm1(-h["alpha"]*tau)/h["alpha"]
                d=np.column_stack((ds,dv/den))
                if payoff=="call_spread":
                    ds2,dv2=heston_greeks(tau,K*np.exp(xs),v,strikes[1],h["alpha"],h["b"],h["rho"],h["sigma"])
                    d=np.column_stack(((ds-ds2)/(strikes[1]-strikes[0]),(dv-dv2)/den/(strikes[1]-strikes[0])))
                vals[it,:,iv,:]=d
        np.savez_compressed(path,deltas=vals,identity=json.dumps(identity,sort_keys=True))
    scales=[]
    for it in range(n_steps): scales.append([max(float(np.median(np.abs(vals[it,:,:,j]))),1e-8) for j in range(2)])
    return HestonDeltaGrid(taus,x_axes,sqrt_v,vals,strikes,payoff,h,tuple(transforms),np.asarray(scales))


def model_delta_heston(S,V,params,*,grid=None,out_of_grid="raise"):
    """Return [N,n,2] holdings; grid mode uses all state axes and exact dates."""
    if hasattr(S,"detach"): S=S.detach().cpu().numpy()
    if hasattr(V,"detach"): V=V.detach().cpu().numpy()
    S=np.asarray(S);V=np.asarray(V);n=S.shape[1]-1
    if S.ndim!=3 or S.shape[2]<1 or V.shape!=S.shape[:2]: raise ValueError("invalid path shapes")
    h=params.get("heston",params);T=float(params["T"]);alpha=float(h["alpha"])
    taus=np.broadcast_to(T-np.arange(n)*T/n,(S.shape[0],n));spots=S[:,:n,0];vars_=V[:,:n]
    if grid is not None: return grid.evaluate(taus,spots,vars_,out_of_grid=out_of_grid)
    strikes=(float(params.get("K1",params.get("strike_1",params.get("K",params.get("strike"))))),)
    payoff=params.get("payoff","call")
    if payoff=="call_spread": strikes+=(float(params.get("K2",params.get("strike_2"))),)
    values=[]
    for strike in strikes:
        ds,dv=heston_greeks(taus,spots,vars_,strike,alpha,float(h["b"]),float(h["rho"]),float(h["sigma"]))
        values.append(np.stack((ds,dv/(-np.expm1(-alpha*taus)/alpha)),axis=-1))
    return values[0] if payoff=="call" else (values[0]-values[1])/(strikes[1]-strikes[0])
