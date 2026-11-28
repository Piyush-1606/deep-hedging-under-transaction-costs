"""Train/evaluate the BS no-cost deep hedge on independent path pools."""
from __future__ import annotations
import time

import numpy as np
import torch
from scipy.stats import norm

from deephedge.benchmarks.bs_delta import model_delta_bs
from deephedge.evaluate import evaluate_strategy
from deephedge.models.features import make_features_bs
from deephedge.models.strategy import DeepHedge
from deephedge.payoffs import european_call
from deephedge.simulators.black_scholes import simulate_bs
from deephedge.train import train
from deephedge.utils.seeding import make_rng

N_TRAIN=100_000
N_VAL=20_000
N_TEST=100_000
N_ITERS=3_000
SEED=2026
S0=K=100.0
SIGMA=.2
T=30/365
N_STEPS=30

def bs_price():
    std=SIGMA*np.sqrt(T); d1=.5*std; d2=-.5*std
    return S0*norm.cdf(d1)-K*norm.cdf(d2)

def metrics_table(rows):
    print(f"{'strategy':<16} {'mean PnL':>12} {'std PnL':>12} {'MSE':>12} {'CVaR loss .95':>16}")
    for name,result in rows:
        print(f"{name:<16} {result['mean_pnl']:12.6f} {result['std_pnl']:12.6f} "
              f"{result['mean_squared_hedging_error']:12.6f} {result['empirical_cvar_0.95']:16.6f}")

def main():
    start=time.time()
    train_paths=simulate_bs(N_TRAIN,N_STEPS,T,S0,SIGMA,make_rng(SEED,"train"))
    val_paths=simulate_bs(N_VAL,N_STEPS,T,S0,SIGMA,make_rng(SEED,"val"))
    test_paths=simulate_bs(N_TEST,N_STEPS,T,S0,SIGMA,make_rng(SEED,"test"))
    to_t=lambda a: torch.as_tensor(a,dtype=torch.float32)
    strn=to_t(train_paths); sval=to_t(val_paths)
    ftrain=make_features_bs(strn,S0); fval=make_features_bs(sval,S0)
    ztrain=to_t(european_call(train_paths[:,-1,0],K))
    zval=to_t(european_call(val_paths[:,-1,0],K))
    p0=bs_price()
    cfg={"risk":"mse","p0":p0,"n_iters":N_ITERS,"eval_every":100,
         "seed":SEED,"batch_size":256,"lr":.005,"cost_eps":0.,
         "run_name":"bs_nocost_mse","torch_num_threads":1,
         "market":"black_scholes","s0":S0,"strike":K,"sigma":SIGMA,
         "T":T,"n_steps":N_STEPS,"n_train_paths":N_TRAIN,
         "n_val_paths":N_VAL,"n_test_paths":N_TEST,
         "model":{"feature_dim":1,"d":1,"recurrent":True,"hidden":16}}
    torch.manual_seed(SEED)
    model=DeepHedge(N_STEPS,1,1,recurrent=True)
    best_model,_,history=train(model,strn,ftrain,ztrain,sval,fval,zval,cfg)
    with torch.no_grad():
        deep_delta=best_model(to_t(make_features_bs(to_t(test_paths),S0))).cpu().numpy()
    bs_delta=model_delta_bs(test_paths,K,SIGMA,T,N_STEPS)
    zero_delta=np.zeros_like(bs_delta)
    ztest=european_call(test_paths[:,-1,0],K)
    rows=[]
    for name,delta in (("unhedged",zero_delta),("BS delta",bs_delta),("deep hedge",deep_delta)):
        rows.append((name,evaluate_strategy(test_paths,delta,ztest,p0,0.,.95,.1)))
    print(f"Training runtime: {time.time()-start:.2f}s; best validation objective: {history['best_val_objective']:.8f}")
    metrics_table(rows)

if __name__=="__main__": main()
