"""Direct characteristic-function Heston model-delta hedge (legacy filename)."""
from __future__ import annotations
import numpy as np
from deephedge.pricing.heston_greeks import heston_greeks

def model_delta_heston(S, V, params):
    """Evaluate stock and variance-swap deltas at each observed state.

    Supports calls and call spreads. No state clipping, interpolation, or
    future path information is used.
    """
    if hasattr(S,"detach"): S=S.detach().cpu().numpy()
    if hasattr(V,"detach"): V=V.detach().cpu().numpy()
    S=np.asarray(S); V=np.asarray(V); n=S.shape[1]-1
    if S.ndim!=3 or S.shape[2]<1 or V.shape!=S.shape[:2]: raise ValueError("invalid path shapes")
    h=params.get("heston",params); T=float(params["T"]); alpha=float(h["alpha"])
    strikes=(float(params.get("K1",params.get("strike_1",params.get("K",params.get("strike"))))),)
    payoff=params.get("payoff","call")
    if payoff=="call_spread": strikes+=(float(params.get("K2",params.get("strike_2"))),)
    if payoff not in ("call","call_spread") or (len(strikes)==2 and strikes[1]<=strikes[0]): raise ValueError("invalid payoff strikes")
    taus=np.broadcast_to(T-np.arange(n)*T/n,(S.shape[0],n))
    spots=S[:,:n,0]; vars_=V[:,:n]
    deltas=[]
    for K in strikes:
        ds,dv=heston_greeks(taus,spots,vars_,K,alpha,float(h["b"]),float(h["rho"]),float(h["sigma"]))
        dswap=dv/( -np.expm1(-alpha*taus)/alpha )
        deltas.append(np.stack((ds,dswap),axis=-1))
    if payoff=="call": return deltas[0]
    return (deltas[0]-deltas[1])/(strikes[1]-strikes[0])
