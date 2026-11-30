"""Fast deterministic checks for the finite-pool training loop."""
import json
import numpy as np
import torch
from scipy.stats import norm
import deephedge.train as training_module

from deephedge.models.features import make_features_bs
from deephedge.models.strategy import DeepHedge
from deephedge.payoffs import european_call
from deephedge.risk import empirical_cvar
from deephedge.simulators.black_scholes import simulate_bs
from deephedge.train import (calibrate_batchnorm, load_checkpoint, position_turnover_penalties,
                             train, validation_objective)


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
    assert len(h1["grad_norm"])==cfg["n_iters"]
    assert np.isfinite(h1["grad_norm"]).all()
    assert h1["grad_norm"]==h1["grad_norm_after_clip"]
    assert len(h1["val_holding_abs_quantiles"])==len(h1["eval_iteration"])
    for date_stats in h1["val_holding_abs_quantiles"]:
        for instrument in date_stats:
            assert instrument["median"] <= instrument["p95"] <= instrument["p99"] <= instrument["max"]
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


def test_batchnorm_calibration_aligns_full_pool_train_and_eval_outputs():
    torch.manual_seed(904)
    model=DeepHedge(3,2,2,output_scale=(1.,25.),normalization="batchnorm")
    features=torch.randn(256,3,2)
    model.train()
    with torch.no_grad(): train_output=model(features)
    drift=calibrate_batchnorm(model,features)
    assert drift is not None and drift["var_abs_max_drift"]>0
    model.eval()
    with torch.no_grad(): eval_output=model(features)
    # Running variance uses the unbiased estimator; full-pool outputs should
    # nevertheless agree closely after the explicit calibration pass.
    assert torch.max(torch.abs(train_output-eval_output)).item()<1e-2


def test_layernorm_has_no_running_statistics_or_batch_dependence():
    torch.manual_seed(905)
    model=DeepHedge(3,2,2,output_scale=(1.,25.),normalization="layernorm")
    x=torch.randn(9,3,2); extra=torch.randn(15,3,2)
    model.train()
    with torch.no_grad(): alone=model(x[:1]); together=model(torch.cat((x[:1],extra)))[:1]
    torch.testing.assert_close(alone,together,rtol=1e-6,atol=1e-7)
    assert calibrate_batchnorm(model,x) is None
    assert not any(isinstance(m,torch.nn.BatchNorm1d) for m in model.modules())


def test_optional_gradient_clipping_is_logged_and_respects_bound(tmp_path):
    S,f,z,p0=_data(n=300)
    Sv,fv,zv,_=_data(seed=73,n=100)
    cfg=_cfg(tmp_path,"mse",124);cfg.update(n_iters=4,eval_every=2,batch_size=64,
      run_name="clip_test",p0=p0,grad_clip_norm=.5)
    _,_,history=train(_model(),S,f,z,Sv,fv,zv,cfg)
    assert max(history["grad_norm"])>.5
    assert max(history["grad_norm_after_clip"])<=.50001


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


def test_position_and_turnover_penalties_match_hand_calculation():
    S=torch.ones(1,3,2,dtype=torch.float64)
    delta=torch.tensor([[[1.,2.],[3.,4.]]],dtype=torch.float64)
    terms=position_turnover_penalties(S,delta,scale=(1.,2.))
    torch.testing.assert_close(terms["position"],torch.tensor(3.75,dtype=torch.float64))
    torch.testing.assert_close(terms["turnover"],torch.tensor(1.75,dtype=torch.float64))


def test_regularized_mse_training_logs_components_and_preserves_baseline_default(tmp_path):
    S,f,z,p0=_data(n=400,steps=2);Sv,fv,zv,_=_data(seed=72,n=200,steps=2)
    cfg=_cfg(tmp_path,"mse",212);cfg.update(n_iters=8,eval_every=4,batch_size=64,p0=p0,
        run_name="regularized",position_reg=.01,turnover_reg=.02,regularization_scale=(1.,))
    model=DeepHedge(2,1,1,recurrent=True,hidden=2,normalization="layernorm")
    _,_,history=train(model,S[:,:,:1],f,z,Sv[:,:,:1],fv,zv,cfg)
    assert len(history["train_position_penalty"])==8
    assert len(history["train_turnover_penalty"])==8
    assert np.isfinite(history["train_loss"]).all()

    # No regularization remains exactly the former MSE objective path.
    cfg0=dict(cfg,position_reg=0.,turnover_reg=0.,run_name="regularization_off")
    model0=DeepHedge(2,1,1,recurrent=True,hidden=2,normalization="layernorm")
    _,_,h0=train(model0,S[:,:,:1],f,z,Sv[:,:,:1],fv,zv,cfg0)
    cfgbase=dict(cfg0,run_name="regularization_default");cfgbase.pop("position_reg");cfgbase.pop("turnover_reg")
    modelbase=DeepHedge(2,1,1,recurrent=True,hidden=2,normalization="layernorm")
    _,_,hb=train(modelbase,S[:,:,:1],f,z,Sv[:,:,:1],fv,zv,cfgbase)
    assert h0["train_loss"]==hb["train_loss"]
    assert h0["val_objective"]==hb["val_objective"]

    # Opting into raw-MSE selection is identical when both coefficients are
    # zero, while the historical default criterion remains regularized-objective.
    cfgraw=dict(cfgbase,run_name="raw_selection_zero_reg",checkpoint_selection="raw_validation_mse")
    modelraw=DeepHedge(2,1,1,recurrent=True,hidden=2,normalization="layernorm")
    _,_,hr=train(modelraw,S[:,:,:1],f,z,Sv[:,:,:1],fv,zv,cfgraw)
    assert h0["train_loss"]==hr["train_loss"]
    assert h0["val_objective"]==hr["val_objective"]
    assert h0["eval_iteration"]==hr["eval_iteration"]
    assert h0["selected_checkpoint_iteration"]==hr["selected_checkpoint_iteration"]


def test_raw_validation_mse_selection_logs_regularization_and_reproduces_batch_prefix(tmp_path):
    S,f,z,p0=_data(seed=81,n=500,steps=2)
    Sv,fv,zv,_=_data(seed=82,n=250,steps=2)
    cfg=_cfg(tmp_path,"mse",919)
    cfg.update(n_iters=12,eval_every=2,batch_size=64,p0=p0,
               checkpoint_selection="raw_validation_mse",record_batch_sequence_hash=True,
               position_reg=.05,turnover_reg=.01,regularization_scale=(1.,),
               run_name="raw_select_regularized")
    best,_,history=train(_model(seed=31),S,f,z,Sv,fv,zv,cfg)

    selected_idx=int(np.argmin(history["val_base_objective"]))
    selected_iteration=history["eval_iteration"][selected_idx]
    assert history["selected_checkpoint_iteration"]==selected_iteration
    assert history["checkpoint_selection"]=="raw_validation_mse"
    assert len(history["val_position_penalty"])==len(history["eval_iteration"])
    assert len(history["val_turnover_penalty"])==len(history["eval_iteration"])
    expected=(np.asarray(history["val_base_objective"])
              +.05*np.asarray(history["val_position_penalty"])
              +.01*np.asarray(history["val_turnover_penalty"]))
    np.testing.assert_allclose(history["val_objective"],expected,rtol=1e-6,atol=1e-7)

    checkpoint=tmp_path/"checkpoints"/cfg["run_name"] / "best.pt"
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
    assert payload["iteration"]==selected_iteration
    assert payload["checkpoint_selection"]=="raw_validation_mse"
    clone=_model(seed=31)
    load_checkpoint(checkpoint,clone)
    best.eval();clone.eval()
    with torch.no_grad():
        torch.testing.assert_close(best(fv),clone(fv),rtol=0,atol=0)

    # A second coefficient set changes gradients but retains the same seeded
    # minibatch index sequence for a fair candidate comparison.
    cfg2=dict(cfg,run_name="raw_select_other_regularization",position_reg=.01,turnover_reg=.05)
    train(_model(seed=31),S,f,z,Sv,fv,zv,cfg2)
    other=json.loads((tmp_path/"results"/cfg2["run_name"] / "history.json").read_text())
    assert history["batch_sequence_sha256"]==other["batch_sequence_sha256"]


def test_optional_validation_snapshots_preserve_each_training_prefix(tmp_path):
    S,f,z,p0=_data(n=300,steps=2);Sv,fv,zv,_=_data(seed=72,n=100,steps=2)
    cfg=_cfg(tmp_path,"mse",321)
    snapshots=tmp_path/"snapshots"
    cfg.update(n_iters=4,eval_every=2,batch_size=64,p0=p0,
               run_name="snapshot_run",checkpoint_snapshots_dir=snapshots)
    model=DeepHedge(2,1,1,recurrent=True,hidden=2,normalization="layernorm")
    train(model,S[:,:,:1],f,z,Sv[:,:,:1],fv,zv,cfg)
    files=sorted(snapshots.glob("iteration_*.pt"))
    assert [p.name for p in files]==[
        "iteration_000000.pt","iteration_000002.pt","iteration_000004.pt"]
    assert [torch.load(p,map_location="cpu",weights_only=False)["iteration"] for p in files]==[0,2,4]


def test_opt_in_plateau_scheduler_and_update_learning_rate_history(tmp_path,monkeypatch):
    S,f,z,p0=_data(n=300,steps=2);Sv,fv,zv,_=_data(seed=72,n=100,steps=2)
    cfg=_cfg(tmp_path,"mse",322)
    cfg.update(n_iters=6,eval_every=2,batch_size=64,p0=p0,lr=.004,
      run_name="plateau_scheduler",lr_scheduler={"name":"reduce_on_plateau","factor":.5,
      "patience":0,"cooldown":0,"min_lr":.001,"threshold":0.})
    monkeypatch.setattr(training_module,"_validation_metrics",lambda *args,**kwargs:{
        "raw_objective":1.0,"regularized_objective":1.0,
        "position_penalty":0.0,"turnover_penalty":0.0})
    model=DeepHedge(2,1,1,recurrent=True,hidden=2,normalization="layernorm")
    _,_,history=train(model,S[:,:,:1],f,z,Sv[:,:,:1],fv,zv,cfg)
    rates=history["learning_rate"]
    assert len(rates)==6
    assert rates[:2]==[.004,.004]
    assert rates[2:]==[.002,.002,.001,.001]
    assert history["learning_rate_at_eval"]==[.004,.002,.001,.001]
