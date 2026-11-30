"""Reproduce the zero-cost Heston LayerNorm baseline for Stage 8B.

One seeded pilot run only. Test paths are simulated and saved after the
validation-selected checkpoint is verified; they are not used for selection.
"""
from __future__ import annotations
import csv, hashlib, json, os, platform, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from deephedge.models.features import make_features_heston
from deephedge.models.strategy import DeepHedge
from deephedge.payoffs import european_call
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.simulators.heston import simulate_heston
from deephedge.train import load_checkpoint, train
from deephedge.utils.seeding import make_rng

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"heston_stage8_training"/"phase_b_baseline"
SEED=314159

def sim(cfg,split):
    h=cfg["heston"]
    return simulate_heston(cfg[f"n_{split}_paths"],cfg["n_steps"],cfg["T"],cfg["s0"],h["v0"],h["alpha"],h["b"],h["rho"],h["sigma"],make_rng(SEED,split),integral_rule=cfg["integral_rule"],n_substeps=cfg["n_substeps"])

def jsonable(x):
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [jsonable(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.integer,np.floating)):return x.item()
    if isinstance(x,Path):return str(x)
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    return x

def history_summary(h):
    tr=np.asarray(h["train_loss"],float);gn=np.asarray(h["grad_norm"],float);gm=np.asarray(h["grad_max_abs"],float)
    return {"iteration_count":len(tr),"evaluation_iterations":h["eval_iteration"],"validation_objectives":h["val_objective"],"best_iteration":int(h["eval_iteration"][int(np.argmin(h["val_objective"]))]),"best_validation_objective":float(h["best_val_objective"]),"initial_validation_objective":float(h["val_objective"][0]),"final_validation_objective":float(h["val_objective"][-1]),"train_loss_first10_mean":float(tr[:10].mean()),"train_loss_last10_mean":float(tr[-10:].mean()),"gradient_norm_p50_p95_max":[float(x) for x in np.quantile(gn,[.5,.95,1.])],"gradient_max_component":float(gm.max()),"gradient_norms_finite":bool(np.isfinite(gn).all()),"grad_clipping_enabled":False,"val_holding_abs_quantiles":h["val_holding_abs_quantiles"]}

def compare_history(reference,h):
    comparisons={}
    for label,ref in reference.items():
        row={"same_training_iterations":ref.get("config",{}).get("n_iters")==len(h["train_loss"]),"same_validation_iterations":ref.get("eval_iteration")==h["eval_iteration"]}
        for key in ("train_loss","val_objective","grad_norm"):
            a=np.asarray(h[key],float);b=np.asarray(ref.get(key,[]),float)
            if a.shape==b.shape:row[key+"_max_abs_difference"]=float(np.max(np.abs(a-b)))
            else:row[key+"_max_abs_difference"]=None
        comparisons[label]=row
    return comparisons

def main():
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    base=yaml.safe_load((ROOT/"configs"/"heston_nocost_pilot.yaml").read_text())
    cfg={**base,"run_name":"stage8_phase_b_baseline","seed":SEED,"split_seeds":{"train":SEED,"val":SEED,"test":SEED},"n_train_paths":2000,"n_val_paths":1000,"n_test_paths":2000,"n_steps":30,"n_substeps":16,"cost_eps":0.,"risk":"mse","batch_size":256,"lr":.005,"n_iters":100,"eval_every":10,"torch_num_threads":1,"normalization":"layernorm","output_scale":[1.,25.],"recurrent_scale":[1.,25.],"position_reg":0.,"turnover_reg":0.,"regularization_scale":[1.,25.],"p0":None,"results_dir":str(OUT/"training_runs"),"checkpoints_dir":str(OUT/"checkpoints")}
    h=cfg["heston"];q=float(heston_call_price(cfg["s0"],cfg["strike"],cfg["T"],h["v0"],h["alpha"],h["b"],h["rho"],h["sigma"]));cfg["p0"]=q
    (OUT/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    seeds={"root_seed":SEED,"train":{"seed":SEED,"stream":"train","stream_id":0},"validation":{"seed":SEED,"stream":"val","stream_id":1},"test":{"seed":SEED,"stream":"test","stream_id":2},"model_initialization_seed":SEED,"minibatch_generator_seed":SEED}
    (OUT/"seeds.json").write_text(json.dumps(seeds,indent=2))
    hardware={"python":platform.python_version(),"platform":platform.platform(),"processor":platform.processor(),"cpu_count":os.cpu_count(),"torch":torch.__version__,"numpy":np.__version__,"scipy":__import__("scipy").__version__,"device":"cpu"}
    (OUT/"hardware.json").write_text(json.dumps(hardware,indent=2))

    print("Simulating train and validation pools",flush=True)
    t=sim(cfg,"train");v=sim(cfg,"val")
    np.savez_compressed(OUT/"train_validation_paths.npz",S_train=t["S"],V_train=t["V"],S_val=v["S"],V_val=v["V"])
    ts=torch.as_tensor(t["S"],dtype=torch.float32);tv=torch.as_tensor(t["V"],dtype=torch.float32)
    vs=torch.as_tensor(v["S"],dtype=torch.float32);vv=torch.as_tensor(v["V"],dtype=torch.float32)
    ft=make_features_heston(ts,tv,cfg["s0"],h["b"]);fv=make_features_heston(vs,vv,cfg["s0"],h["b"])
    zt=torch.as_tensor(european_call(t["S"][:,-1,0],cfg["strike"]),dtype=torch.float32)
    zv=torch.as_tensor(european_call(v["S"][:,-1,0],cfg["strike"]),dtype=torch.float32)
    torch.set_num_threads(1);torch.manual_seed(SEED)
    net=DeepHedge(cfg["n_steps"],2,2,recurrent=True,output_scale=(1.,25.),recurrent_scale=(1.,25.),normalization="layernorm")
    run_cfg={**cfg,"run_name":"phase_b_baseline","p0":q,"cost_eps":0.,"position_reg":0.,"turnover_reg":0.}
    best,_,history=train(net,ts,ft,zt,vs,fv,zv,run_cfg)
    history_path=OUT/"training_runs"/"phase_b_baseline"/"history.json"
    (OUT/"training_history.json").write_text(history_path.read_text())
    selection_index=int(np.argmin(history["val_objective"]));selected_iteration=int(history["eval_iteration"][selection_index])

    # Verify payload, selection iteration, and returned/restored model state.
    best_path=OUT/"checkpoints"/"phase_b_baseline"/"best.pt"
    payload=torch.load(best_path,map_location="cpu",weights_only=False)
    if int(payload["iteration"])!=selected_iteration:raise RuntimeError("best checkpoint iteration disagrees with validation history")
    clone=DeepHedge(cfg["n_steps"],2,2,recurrent=True,output_scale=(1.,25.),recurrent_scale=(1.,25.),normalization="layernorm")
    loaded=load_checkpoint(best_path,clone)
    if int(loaded["iteration"])!=selected_iteration:raise RuntimeError("checkpoint round-trip changed selected iteration")
    best.eval();clone.eval()
    with torch.no_grad():
        pred=best(fv[:64]);pred_clone=clone(fv[:64])
    torch.testing.assert_close(pred,pred_clone,rtol=0,atol=0)
    # Compare all returned and checkpoint weights, including buffers.
    for k,x in best.state_dict().items():
        if not torch.equal(x,clone.state_dict()[k]):raise RuntimeError(f"restored checkpoint mismatch at {k}")
    (OUT/"selection_verification.json").write_text(json.dumps({"selection_rule":"minimum full-validation objective at iterations [0,10,...,100]","selected_iteration":selected_iteration,"best_validation_objective":history["best_val_objective"],"checkpoint_iteration":int(payload["iteration"]),"round_trip_outputs_exact":True,"returned_model_state_matches_checkpoint":True,"test_used_for_selection":False},indent=2))

    # Save held-out paths only after validation selection and checkpoint verification.
    print("Validation-selected checkpoint verified; now generating untouched test paths",flush=True)
    te=sim(cfg,"test")
    np.savez_compressed(OUT/"test_paths.npz",S_test=te["S"],V_test=te["V"],Z_test=european_call(te["S"][:,-1,0],cfg["strike"]))
    fingerprint={"n_test_paths":cfg["n_test_paths"],"sha256_S":hashlib.sha256(np.ascontiguousarray(te["S"]).view(np.uint8)).hexdigest(),"sha256_V":hashlib.sha256(np.ascontiguousarray(te["V"]).view(np.uint8)).hexdigest(),"test_metrics_evaluated":False}
    (OUT/"test_path_fingerprint.json").write_text(json.dumps(fingerprint,indent=2))

    # Explicit time-series exports for gradients and validation holding sizes.
    with (OUT/"loss_and_gradient_history.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["iteration","train_minibatch_objective","train_base_mse","gradient_norm","gradient_max_component","validation_objective"])
        val_by_iter=dict(zip(history["eval_iteration"],history["val_objective"]))
        for i in range(cfg["n_iters"]):w.writerow([i+1,history["train_loss"][i],history["train_base_objective"][i],history["grad_norm"][i],history["grad_max_abs"][i],val_by_iter.get(i+1,"")])
    (OUT/"gradient_diagnostics.json").write_text(json.dumps({"norm_p50_p95_max":[float(x) for x in np.quantile(history["grad_norm"],[.5,.95,1.])],"max_component_abs":float(max(history["grad_max_abs"])),"finite":bool(np.isfinite(history["grad_norm"]).all() and np.isfinite(history["grad_max_abs"]).all()),"clip_configured":False,"norm_before_clip":history["grad_norm"],"norm_after_clip":history["grad_norm_after_clip"]},indent=2))
    hold={str(k):history["val_holding_abs_quantiles"][i] for i,k in enumerate(history["eval_iteration"])}
    (OUT/"validation_holding_distributions.json").write_text(json.dumps(hold,indent=2))
    summary=history_summary(history);(OUT/"training_summary.json").write_text(json.dumps(summary,indent=2))

    # Existing Stage 5 and Stage 7 are exact config matches; Stage 6 used a
    # 100k/20k pool and is context only, not a like-for-like curve comparison.
    old5=json.loads((ROOT/"results/heston_stage5/training_histories.json").read_text())
    old7=json.loads((ROOT/"results/heston_stage7_cost_pilot/training_histories.json").read_text())
    old6=json.loads((ROOT/"results/heston_stage6_final/training_histories.json").read_text())
    refs={"stage5_normalized25_baseline":old5["normalized25_baseline"],"stage7_plain_eps_0":old7["plain_eps_0"]}
    comp=compare_history(refs,history)
    comp["stage6_C_unregularized_context"]={"comparable":False,"reason":"Stage 6 used 100,000 training and 20,000 validation paths; this reproduction uses 2,000 and 1,000.","same_validation_iterations":old6["C_unregularized"]["eval_iteration"]==history["eval_iteration"],"stage6_best_iteration":int(old6["C_unregularized"]["eval_iteration"][int(np.argmin(old6["C_unregularized"]["val_objective"]))]),"stage6_best_validation_objective":float(old6["C_unregularized"]["best_val_objective"])}
    (OUT/"baseline_history_comparison.json").write_text(json.dumps(comp,indent=2))
    plot_curves(history,refs,old6["C_unregularized"])
    (OUT/"runtime.json").write_text(json.dumps({"elapsed_seconds":time.perf_counter()-started,"hardware":hardware},indent=2))
    print(json.dumps({"premium":q,"summary":summary,"comparison":comp,"artifacts":str(OUT)},indent=2))

def plot_curves(h,refs,stage6):
    x=np.arange(1,len(h["train_loss"])+1);tr=np.asarray(h["train_loss"]);sm=np.convolve(tr,np.ones(10)/10,mode="valid")
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(x,tr,alpha=.24,lw=.7,label="train minibatch objective");ax.plot(np.arange(10,len(tr)+1),sm,lw=1.5,label="train 10-step mean");ax.plot(h["eval_iteration"],h["val_objective"],marker="o",label="validation objective");ax.set(xlabel="Iteration",ylabel="MSE objective",title="Stage 8B reproduced training history");ax.legend();fig.tight_layout();fig.savefig(OUT/"loss_curves.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(h["eval_iteration"],h["val_objective"],marker="o",lw=2,label="Stage 8B reproduction")
    for label,ref in refs.items():ax.plot(ref["eval_iteration"],ref["val_objective"],marker=".",ls="--",label=label)
    ax.plot(stage6["eval_iteration"],stage6["val_objective"],marker="x",ls=":",label="Stage 6 C (larger pool; context)")
    ax.set(xlabel="Iteration",ylabel="Validation objective",title="Validation history comparison");ax.legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/"baseline_comparison.png",dpi=160);plt.close(fig)
    dates=np.asarray(h["eval_iteration"]);hold=h["val_holding_abs_quantiles"]
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for j,name in enumerate(("stock","variance swap")):
        p95=[row[j]["p95"] for row in hold];mx=[row[j]["max"] for row in hold]
        axs[j].plot(dates,p95,marker="o",label="P95 |holding|");axs[j].plot(dates,mx,marker=".",label="max |holding|");axs[j].set(xlabel="Iteration",ylabel="Absolute units",title=f"Validation {name} holdings");axs[j].legend()
    fig.tight_layout();fig.savefig(OUT/"holding_distributions.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(x,h["grad_norm"],lw=.9);ax.axhline(np.quantile(h["grad_norm"],.95),ls="--",label="gradient norm P95");ax.set(xlabel="Iteration",ylabel="Global gradient norm",title="Gradient diagnostics");ax.legend();fig.tight_layout();fig.savefig(OUT/"gradient_norms.png",dpi=160);plt.close(fig)

if __name__=="__main__":main()
