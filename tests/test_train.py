"""Fast deterministic checks for the finite-pool training loop."""
import numpy as np
import torch
from scipy.stats import norm

from deephedge.models.features import make_features_bs
from deephedge.models.strategy import DeepHedge
from deephedge.payoffs import european_call
from deephedge.risk import empirical_cvar
from deephedge.simulators.black_scholes import simulate_bs
from deephedge.train import load_checkpoint, train, validation_objective


def _data(seed=71, n=2000, steps=2):
    T=30/365; sigma=.2; s0=K=100.
    rng=np.random.default_rng(seed)
    S=simulate_bs(n,steps,T,s0,sigma,rng)
    f=make_features_bs(torch.tensor(S,dtype=torch.float32),s0)
    z=torch.tensor(european_call(S[:,-1,0],K),dtype=torch.float32)
    std=sigma*np.sqrt(T); p0=s0*norm.cdf(.5*std)-K*norm.cdf(-.5*std)
    return S,f,z,p0


def _cfg(tmp_path,risk="mse",seed=123):
    return {"risk":risk,"p0":0.0 if risk!="mse" else 100*norm.cdf(.5*.2*np.sqrt(30/365))-100*norm.cdf(-.5*.2*np.sqrt(30/365)),
            "n_iters":200,"eval_every":20,"batch_size":64,"lr":.005,
            "cost_eps":0.,"cvar_alpha":.5,"lam":.1,"seed":seed,
            "run_name":f"{risk}_{seed}","results_dir":tmp_path/"results",
            "checkpoints_dir":tmp_path/"checkpoints","torch_num_threads":1}


def _model(steps=2,seed=22):
    torch.manual_seed(seed)
    return DeepHedge(steps,1,1,recurrent=True,hidden=2)


def test_mse_improves_validation_reproducibly_and_checkpoints_round_trip(tmp_path):
    S,f,z,p0=_data()
    Sv,fv,zv,_=_data(seed=72,n=500)
    cfg=_cfg(tmp_path,"mse",123); cfg["p0"]=p0
    m1=_model(); best,w,h1=train(m1,S,f,z,Sv,fv,zv,cfg)
    # Repeatability and seed sensitivity use a short run so the unit test
    # covers deterministic sampling without duplicating the 200-step fit.
    cfg_repeat=_cfg(tmp_path,"mse",123); cfg_repeat["p0"]=p0
    cfg_repeat["run_name"]="mse_repeat"
    cfg_repeat["n_iters"]=10; cfg_repeat["eval_every"]=5
    _,_,h2=train(_model(),S,f,z,Sv,fv,zv,cfg_repeat)
    _,_,h3=train(_model(),S,f,z,Sv,fv,zv,cfg_repeat)
    for key in ("train_loss","val_objective","eval_iteration","w"):
        assert h2[key]==h3[key]
    cfg_other=_cfg(tmp_path,"mse",124); cfg_other["p0"]=p0
    cfg_other["run_name"]="mse_other"
    cfg_other["n_iters"]=10; cfg_other["eval_every"]=5
    _,_,h_other=train(_model(),S,f,z,Sv,fv,zv,cfg_other)
    assert h2["train_loss"] != h_other["train_loss"]
    assert h1["best_val_objective"] < h1["val_objective"][0]
    clone=_model()
    load_checkpoint(tmp_path/"checkpoints"/cfg["run_name"] / "best.pt",clone)
    best.eval(); clone.eval()
    with torch.no_grad():
        torch.testing.assert_close(best(f[:32]),clone(f[:32]),rtol=0,atol=0)


def test_validation_eval_does_not_change_parameters_or_batchnorm_state(tmp_path):
    S,f,z,p0=_data(n=400)
    model=_model()
    model.train()
    before={k:v.clone() for k,v in model.state_dict().items()}
    cfg=_cfg(tmp_path,"mse"); cfg["p0"]=p0
    validation_objective(model,torch.tensor(S[:100],dtype=torch.float32),f[:100],z[:100],cfg)
    assert model.training
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value,before[key],rtol=0,atol=0)


def test_eval_output_independent_of_other_batch_paths():
    # Float64 makes this a meaningful independence check rather than a check
    # of small batch-shape-dependent float32 GEMM rounding differences.
    model=_model().double().eval()
    x=torch.randn(8,2,1,dtype=torch.float64); other=torch.randn(15,2,1,dtype=torch.float64)
    with torch.no_grad():
        alone=model(x[:1]); together=model(torch.cat((x[:1],other)))[:1]
    torch.testing.assert_close(alone,together,rtol=1e-12,atol=1e-14)


def test_cvar_w_trains_and_validation_is_no_worse_than_no_trade(tmp_path):
    S,f,z,_=_data()
    Sv,fv,zv,_=_data(seed=72,n=500)
    cfg=_cfg(tmp_path,"cvar",456)
    model,w,history=train(_model(seed=35),S,f,z,Sv,fv,zv,cfg)
    assert len(history["w"])>=2 and history["w"][-1] != history["w"][0]
    assert any(grad is not None and abs(grad)>0 for grad in history["w_grad"])
    pnl_no_trade=-zv
    no_trade=float(empirical_cvar(-pnl_no_trade,.5))
    trained=validation_objective(model,torch.tensor(Sv,dtype=torch.float32),fv,zv,cfg,
                                 torch.tensor(w,dtype=torch.float32))
    assert trained <= no_trade
