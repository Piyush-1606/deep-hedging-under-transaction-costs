"""CPU report for direct Heston model-delta hedging."""
import time
import numpy as np
from scipy.stats import norm
from deephedge.benchmarks.heston_delta_grid import model_delta_heston
from deephedge.evaluate import evaluate_strategy, summarize_holdings
from deephedge.payoffs import european_call, call_spread
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.simulators.heston import simulate_heston
from deephedge.utils.seeding import make_rng

N_SUBSTEPS = 16
N_PATHS = 100_000
T=30/365; S0=100.; K1=100.; K2=101.
H={"alpha":1.,"b":.04,"rho":-.7,"sigma":2.}

def paths(n,steps,seed=2025):
    return simulate_heston(n,steps,T,S0,.04,H["alpha"],H["b"],H["rho"],H["sigma"],make_rng(seed,"test"),n_substeps=N_SUBSTEPS)

def run_case(label,ps,spread=False,eps=0.):
    s,v=ps["S"],ps["V"]
    args={**H,"T":T,"K":K1}
    if spread: args.update(payoff="call_spread",K1=K1,K2=K2)
    start=time.perf_counter(); d=model_delta_heston(s,v,args); runtime=time.perf_counter()-start
    p1=heston_call_price(S0,K1,T,.04,**H)
    p0=(p1-heston_call_price(S0,K2,T,.04,**H))/(K2-K1) if spread else p1
    z=call_spread(s[:,-1,0],K1,K2) if spread else european_call(s[:,-1,0],K1)
    out=evaluate_strategy(s,d,z,p0,eps,.95,.1)
    se=out["std_pnl"]/np.sqrt(len(z))
    print(f"{label}: runtime={runtime:.2f}s p0={p0:.8f} mean_PnL={out['mean_pnl']:.8f} SE={se:.8f} std={out['std_pnl']:.8f} CVaR50/95/99={out['empirical_cvar_0.5']:.6g}/{out['empirical_cvar_0.95']:.6g}/{out['empirical_cvar_0.99']:.6g} costs={out['mean_transaction_cost']:.8g} turnover={out['mean_turnover']:.8g}")
    print("holdings:",summarize_holdings(d))
    return out

def main():
    ps=paths(N_PATHS,30)
    print(f"paths={N_PATHS} n_substeps={N_SUBSTEPS} seed stream=test")
    for spread in (False,True):
        title="call spread 100-101" if spread else "call 100"
        result=run_case(title,ps,spread)
        print(f"{title}: mean P&L statistically consistent with zero at 4 SE: {abs(result['mean_pnl']) <= 4*result['std_pnl']/np.sqrt(N_PATHS)}")
    # Requested reference cost setting for call hedge.
    run_case("call 100 eps=0.01",ps,False,.01)
    for n in (10,30,60):
        # Same seed gives a paired test stream, with identical fine-grid cadence.
        sample=paths(N_PATHS,n)
        out=run_case(f"call hedge n_steps={n}",sample)
        print(f"hedging-error std n={n}: {out['std_pnl']:.8f}")

if __name__=="__main__": main()
