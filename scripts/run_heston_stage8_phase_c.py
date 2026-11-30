"""Stage 8C: one continuous 500-update run, budget-prefix comparisons.

All budgets select their best checkpoint from one trajectory. Validation
snapshots are enabled through the trainer's opt-in checkpoint-only feature;
the optimization dynamics and default trainer behavior are unchanged.
"""
from __future__ import annotations
import hashlib,json,os,platform,shutil,time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from deephedge.models.features import make_features_heston
from deephedge.models.strategy import DeepHedge
from deephedge.portfolio import terminal_pnl_breakdown
from deephedge.risk import empirical_cvar
from deephedge.train import load_checkpoint,train

ROOT=Path(__file__).resolve().parents[1]
PHASE_B=ROOT/"results"/"heston_stage8_training"/"phase_b_baseline"
OUT=ROOT/"results"/"heston_stage8_training"/"phase_c_longer_training"
SEED=314159
BUDGETS=(100,300,500)

def model():
    torch.manual_seed(SEED)
    return DeepHedge(30,2,2,recurrent=True,output_scale=(1.,25.),recurrent_scale=(1.,25.),normalization="layernorm")

def paired(a,b,label):
    d=np.asarray(a)-np.asarray(b);se=float(d.std(ddof=1)/np.sqrt(d.size))
    return {"comparison":label,"mean_difference":float(d.mean()),"se":se,"ci95":[float(d.mean()-1.96*se),float(d.mean()+1.96*se)],"std_difference":float(d.std(ddof=1))}

def evaluate(S,delta,Z,q):
    result=terminal_pnl_breakdown(torch.as_tensor(S,dtype=torch.float64),torch.as_tensor(delta,dtype=torch.float64),torch.as_tensor(Z,dtype=torch.float64),q,0.,liquidate_at_T=False)
    pnl=result["pnl"].numpy();n=pnl.size;se=float(pnl.std(ddof=1)/np.sqrt(n))
    d=np.asarray(delta);absolute=np.abs(d);previous=np.concatenate((np.zeros_like(d[:,:1]),d[:,:-1]),axis=1)
    trades=np.abs(d-previous);turn=trades.sum(axis=1)
    step_change=np.abs(d[:,1:]-d[:,:-1]) if d.shape[1]>1 else np.zeros_like(d[:,:1])
    def quant(a):return {"p50":float(np.quantile(a,.5)),"p95":float(np.quantile(a,.95)),"p99":float(np.quantile(a,.99)),"max":float(np.max(a))}
    holdings={"stock_abs":quant(absolute[:,:,0]),"variance_swap_abs":quant(absolute[:,:,1]),"stock_horizon_turnover_mean":float(turn[:,0].mean()),"stock_horizon_turnover_p95":float(np.quantile(turn[:,0],.95)),"variance_swap_horizon_turnover_mean":float(turn[:,1].mean()),"variance_swap_horizon_turnover_p95":float(np.quantile(turn[:,1],.95)),"total_horizon_turnover_mean":float(turn.sum(axis=1).mean()),"consecutive_stock_change_abs":quant(step_change[:,:,0]),"consecutive_variance_swap_change_abs":quant(step_change[:,:,1])}
    return {"n":n,"mean_pnl":float(pnl.mean()),"mean_pnl_se":se,"mean_pnl_ci95":[float(pnl.mean()-1.96*se),float(pnl.mean()+1.96*se)],"std_pnl":float(pnl.std(ddof=1)),"mse":float(np.mean(pnl**2)),"rmse":float(np.sqrt(np.mean(pnl**2))),"cvar95_loss":float(empirical_cvar(torch.as_tensor(-pnl),.95)),"cvar99_loss":float(empirical_cvar(torch.as_tensor(-pnl),.99)),"gross_pnl_mean":float(result["gains"].mean()),"cost_mean":float(result["costs"].mean()),"holdings_turnover":holdings,"pnl_paths":pnl}

def model_metrics(S,V,Z,q,net):
    net.eval()
    with torch.no_grad():
        f=make_features_heston(torch.as_tensor(S,dtype=torch.float32),torch.as_tensor(V,dtype=torch.float32),100.,.04)
        chunks=[net(f[k:k+512]).cpu().numpy() for k in range(0,len(S),512)]
    return evaluate(S,np.concatenate(chunks),Z,q),np.concatenate(chunks)

def checkpoint_diagnostics(snapshot_dir,iterations,S_val,V_val,Z_val,q):
    result={}
    f=make_features_heston(torch.as_tensor(S_val,dtype=torch.float32),torch.as_tensor(V_val,dtype=torch.float32),100.,.04)
    for it in iterations:
        net=model();p=snapshot_dir/f"iteration_{it:06d}.pt";payload=load_checkpoint(p,net)
        with torch.no_grad():delta=net(f).cpu().numpy()
        r=evaluate(S_val,delta,Z_val,q)
        result[str(it)]={"validation_mse":r["mse"],"validation_mean_pnl":r["mean_pnl"],"holdings_turnover":r["holdings_turnover"]}
    return result

def main():
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    # Reuse the exact Phase B simulated pools; test paths are not opened yet.
    with np.load(PHASE_B/"train_validation_paths.npz") as z:
        S_tr=z["S_train"].copy();V_tr=z["V_train"].copy();S_val=z["S_val"].copy();V_val=z["V_val"].copy()
    cfg=yaml.safe_load((PHASE_B/"config.yaml").read_text())
    q=float(cfg["p0"]);K=float(cfg["strike"]);s0=float(cfg["s0"]);b=float(cfg["heston"]["b"])
    ft=make_features_heston(torch.as_tensor(S_tr,dtype=torch.float32),torch.as_tensor(V_tr,dtype=torch.float32),s0,b)
    fv=make_features_heston(torch.as_tensor(S_val,dtype=torch.float32),torch.as_tensor(V_val,dtype=torch.float32),s0,b)
    Ztr=np.maximum(S_tr[:,-1,0]-K,0.);Zval=np.maximum(S_val[:,-1,0]-K,0.)
    ztr=torch.as_tensor(Ztr,dtype=torch.float32);zval=torch.as_tensor(Zval,dtype=torch.float32)
    cfg_run={**cfg,"run_name":"continuous_500_updates","n_iters":500,"eval_every":10,"seed":SEED,"p0":q,"cost_eps":0.,"risk":"mse","position_reg":0.,"turnover_reg":0.,"results_dir":str(OUT/"training_runs"),"checkpoints_dir":str(OUT/"checkpoints"),"checkpoint_snapshots_dir":str(OUT/"snapshots")}
    (OUT/"config.yaml").write_text(yaml.safe_dump({**cfg_run,"budget_prefixes":list(BUDGETS),"trajectory":"single 500-update run; all three budgets use best snapshot within the corresponding prefix"},sort_keys=False))
    hardware={"python":platform.python_version(),"platform":platform.platform(),"processor":platform.processor(),"cpu_count":os.cpu_count(),"torch":torch.__version__,"numpy":np.__version__,"device":"cpu"}
    (OUT/"hardware.json").write_text(json.dumps(hardware,indent=2))
    (OUT/"seeds.json").write_text((PHASE_B/"seeds.json").read_text())
    np.savez_compressed(OUT/"train_validation_paths.npz",S_train=S_tr,V_train=V_tr,S_val=S_val,V_val=V_val)

    print("Running one continuous 500-iteration trajectory",flush=True)
    net=model();best,_,hist=train(net,torch.as_tensor(S_tr,dtype=torch.float32),ft,ztr,torch.as_tensor(S_val,dtype=torch.float32),fv,zval,cfg_run)
    hist_path=OUT/"training_runs"/"continuous_500_updates"/"history.json"
    (OUT/"training_history.json").write_text(hist_path.read_text())
    baseline=json.loads((PHASE_B/"training_history.json").read_text())
    prefix={"train_loss_max_abs_difference_first_100":float(np.max(np.abs(np.asarray(hist["train_loss"][:100])-np.asarray(baseline["train_loss"])))),"validation_max_abs_difference_iterations_0_to_100":float(np.max(np.abs(np.asarray(hist["val_objective"][:11])-np.asarray(baseline["val_objective"])))),"gradient_norm_max_abs_difference_first_100":float(np.max(np.abs(np.asarray(hist["grad_norm"][:100])-np.asarray(baseline["grad_norm"]))))}
    prefix["first_100_updates_exact_match_phase_b"]=all(v==0. for k,v in prefix.items() if "difference" in k)
    (OUT/"phase_b_prefix_verification.json").write_text(json.dumps(prefix,indent=2))
    if not prefix["first_100_updates_exact_match_phase_b"]:raise RuntimeError(f"first 100 updates diverged from Phase B: {prefix}")

    val_iterations=hist["eval_iteration"];val=np.asarray(hist["val_objective"])
    chosen={};models={};selection={}
    snapshot_dir=OUT/"snapshots"
    for budget in BUDGETS:
        allowed=np.flatnonzero(np.asarray(val_iterations)<=budget);idx=int(allowed[np.argmin(val[allowed])]);it=int(val_iterations[idx])
        src=snapshot_dir/f"iteration_{it:06d}.pt";destdir=OUT/"checkpoints"/f"budget_{budget}";destdir.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,destdir/"best.pt");shutil.copy2(snapshot_dir/f"iteration_{budget:06d}.pt",destdir/"last.pt")
        candidate=model();payload=load_checkpoint(destdir/"best.pt",candidate)
        if int(payload["iteration"])!=it:raise RuntimeError(f"budget {budget}: wrong selected checkpoint iteration")
        source_copy=model();source_payload=load_checkpoint(src,source_copy)
        if int(source_payload["iteration"])!=it:raise RuntimeError("source snapshot iteration mismatch")
        with torch.no_grad():
            selected_val=candidate(fv[:64]);saved_val=source_copy(fv[:64])
        torch.testing.assert_close(selected_val,saved_val,rtol=0,atol=0)
        if not torch.isfinite(selected_val).all():raise RuntimeError("selected checkpoint produced non-finite outputs")
        models[budget]=candidate
        selection[str(budget)]={"budget_iterations":budget,"selected_best_validation_iteration":it,"best_validation_objective":float(val[idx]),"final_validation_objective_at_budget":float(val[budget//10]),"checkpoint":str(destdir/"best.pt"),"restoration_iteration_matches":True}
    (OUT/"selection.json").write_text(json.dumps({"selection_rule":"minimum full validation objective among snapshots at iteration 0 and every 10 updates up to each budget","budgets":selection,"test_used_for_selection":False,"same_single_optimization_trajectory":True},indent=2))

    # Saved validation holding summaries already cover every evaluation point.
    hold_history={str(it):hist["val_holding_abs_quantiles"][i] for i,it in enumerate(val_iterations)}
    (OUT/"validation_holding_quantiles_by_iteration.json").write_text(json.dumps(hold_history,indent=2))
    val_snaps=checkpoint_diagnostics(snapshot_dir,val_iterations,S_val,V_val,Zval,q)
    (OUT/"validation_turnover_by_iteration.json").write_text(json.dumps(val_snaps,indent=2))
    selected_val_metrics={}
    for budget,candidate in models.items():
        rr,_=model_metrics(S_val,V_val,Zval,q,candidate);rr.pop("pnl_paths")
        full_train,_=model_metrics(S_tr,V_tr,Ztr,q,candidate);full_train.pop("pnl_paths")
        selected_val_metrics[str(budget)]={"train_full_pool":full_train,"validation_full_pool":rr}
    (OUT/"selected_train_validation_metrics.json").write_text(json.dumps(selected_val_metrics,indent=2))
    stability={"validation_objective_initial":float(hist["val_objective"][0]),"validation_objective_final_500":float(hist["val_objective"][-1]),"validation_objective_best":float(np.min(hist["val_objective"])),"validation_best_iteration_500":int(hist["eval_iteration"][int(np.argmin(hist["val_objective"]))]),"validation_objective_400_to_500_change":float(hist["val_objective"][-1]-hist["val_objective"][-11]),"selected_budget_train_validation_mse":{k:{"train":v["train_full_pool"]["mse"],"validation":v["validation_full_pool"]["mse"]} for k,v in selected_val_metrics.items()},"selected_budget_holding_and_turnover":{str(b):selected_val_metrics[str(b)]["validation_full_pool"]["holdings_turnover"] for b in BUDGETS},"selection_is_validation_only":True}
    (OUT/"convergence_diagnostics.json").write_text(json.dumps(stability,indent=2))

    # Freeze choices before reading the test arrays.
    (OUT/"test_selection_gate.json").write_text(json.dumps({"selection_frozen":True,"selected_iterations":{k:v["selected_best_validation_iteration"] for k,v in selection.items()},"test_opened_after_selection":True},indent=2))
    with np.load(PHASE_B/"test_paths.npz") as testfile:S_test=testfile["S_test"].copy();V_test=testfile["V_test"].copy();Z_test=testfile["Z_test"].copy()
    test_fp=json.loads((PHASE_B/"test_path_fingerprint.json").read_text())
    observed=hashlib.sha256(np.ascontiguousarray(S_test).view(np.uint8)).hexdigest()
    if observed!=test_fp["sha256_S"]:raise RuntimeError("Phase B common test path fingerprint mismatch")
    all_metrics={};all_pnl={};all_delta={}
    for budget,candidate in models.items():
        met,d=model_metrics(S_test,V_test,Z_test,q,candidate);all_pnl[str(budget)]=met.pop("pnl_paths");all_delta[str(budget)]=d;all_metrics[str(budget)]=met
    paired_rows=[paired(all_pnl["100"],all_pnl["300"],"100-update best minus 300-update best"),paired(all_pnl["100"],all_pnl["500"],"100-update best minus 500-update best"),paired(all_pnl["300"],all_pnl["500"],"300-update best minus 500-update best")]
    (OUT/"test_metrics.json").write_text(json.dumps({"common_test_paths":len(Z_test),"source":"Phase B independent test pool; accessed after selection gate","metrics_by_budget":all_metrics,"paired_pnl_differences":paired_rows},indent=2))
    np.savez_compressed(OUT/"test_pathwise_results.npz",**{f"pnl_{k}":x for k,x in all_pnl.items()},**{f"delta_{k}":x for k,x in all_delta.items()})

    grads=np.asarray(hist["grad_norm"],float)
    (OUT/"gradient_diagnostics.json").write_text(json.dumps({"norm_p50_p95_max":[float(x) for x in np.quantile(grads,[.5,.95,1.])],"max_component_abs":float(max(hist["grad_max_abs"])),"all_finite":bool(np.isfinite(grads).all() and np.isfinite(hist["grad_max_abs"]).all()),"clipping_enabled":False,"gradient_norms":hist["grad_norm"],"gradient_max_abs_per_iteration":hist["grad_max_abs"]},indent=2))
    make_plots(hist,val_snaps,all_metrics,all_pnl)
    (OUT/"runtime.json").write_text(json.dumps({"elapsed_seconds":time.perf_counter()-started,"hardware":hardware},indent=2))
    make_report(hist,selection,selected_val_metrics,all_metrics,paired_rows,prefix,grads)
    print((OUT/"report.md").read_text())

def make_plots(hist,snaps,test_metrics,pnls):
    x=np.arange(1,len(hist["train_loss"])+1);tr=np.asarray(hist["train_loss"]);smooth=np.convolve(tr,np.ones(10)/10,mode="valid")
    fig,ax=plt.subplots(figsize=(9,4));ax.plot(x,tr,alpha=.18,lw=.6,label="minibatch train objective");ax.plot(np.arange(10,len(tr)+1),smooth,lw=1.5,label="10-update train mean");ax.plot(hist["eval_iteration"],hist["val_objective"],marker="o",label="full validation objective");
    for budget in BUDGETS:ax.axvline(budget,alpha=.2,ls=":")
    ax.set(xlabel="Iteration",ylabel="MSE",title="Single 500-update training trajectory");ax.legend();fig.tight_layout();fig.savefig(OUT/"loss_curves.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(x,hist["grad_norm"],lw=.9);ax.set(xlabel="Iteration",ylabel="Global gradient norm",title="Gradient norm by update");fig.tight_layout();fig.savefig(OUT/"gradient_norms.png",dpi=160);plt.close(fig)
    phase_b=json.loads((PHASE_B/"training_history.json").read_text())
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(hist["eval_iteration"],hist["val_objective"],marker="o",label="single 500-update run");ax.plot(phase_b["eval_iteration"],phase_b["val_objective"],marker=".",ls="--",label="Phase B 100-update baseline")
    for budget in BUDGETS:ax.axvline(budget,color="grey",alpha=.25,ls=":")
    ax.set(xlabel="Iteration",ylabel="Full validation MSE",title="Validation curve and budget prefixes");ax.legend();fig.tight_layout();fig.savefig(OUT/"baseline_comparison.png",dpi=160);plt.close(fig)
    its=np.asarray([int(k) for k in snaps]);fig,axs=plt.subplots(1,2,figsize=(10,4))
    for j,(inst,field) in enumerate((("stock","instrument_0"),("variance swap","instrument_1"))):
        # Quantile time series is saved by the trainer; turnover and sequential
        # change are recomputed from each saved model snapshot.
        key=f"instrument_{j}"
        hold_p95=[hist["val_holding_abs_quantiles"][idx][j]["p95"] for idx in range(len(its))]
        hold_max=[hist["val_holding_abs_quantiles"][idx][j]["max"] for idx in range(len(its))]
        axs[j].plot(its,hold_p95,marker="o",label="abs holding P95");axs[j].plot(its,hold_max,marker=".",label="abs holding max");axs[j].set(xlabel="Iteration",ylabel="Holding units",title=f"Validation {inst} holdings");axs[j].legend()
    fig.tight_layout();fig.savefig(OUT/"holding_growth.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for budget in BUDGETS:
        rr=test_metrics[str(budget)];axs[0].scatter(budget,rr["mse"],label=f"{budget}: test MSE {rr['mse']:.3f}")
        axs[1].scatter(budget,rr["holdings_turnover"]["total_horizon_turnover_mean"])
    axs[0].plot(BUDGETS,[test_metrics[str(b)]["mse"] for b in BUDGETS],alpha=.6);axs[0].set(xlabel="Training budget",ylabel="Test MSE",title="Selected checkpoint test MSE");axs[0].legend(fontsize=7)
    axs[1].plot(BUDGETS,[test_metrics[str(b)]["holdings_turnover"]["total_horizon_turnover_mean"] for b in BUDGETS]);axs[1].set(xlabel="Training budget",ylabel="Mean horizon turnover",title="Selected checkpoint turnover");fig.tight_layout();fig.savefig(OUT/"test_mse_turnover.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));pooled=np.concatenate(list(pnls.values()));lims=np.quantile(pooled,[.005,.995])
    for budget,a in pnls.items():ax.hist(a,bins=60,density=True,histtype="step",label=f"budget {budget}",range=tuple(lims))
    ax.set(xlabel="Test terminal P&L",ylabel="Density",title="Selected checkpoint test P&L");ax.legend();fig.tight_layout();fig.savefig(OUT/"test_pnl_distributions.png",dpi=160);plt.close(fig)

def make_report(hist,selection,val_metrics,test_metrics,paired_rows,prefix,grads):
    lines=["# Stage 8C longer-training comparison","","## Method","", "One continuous 500-update CPU run was performed on the exact Phase B training and validation pools, with the same initialization, seed, batch size 256, Adam lr 0.005, LayerNorm strategy, recurrence/output scales [1,25], MSE objective, zero costs and validation cadence of 10 updates. Checkpoint-only snapshots were saved at each validation point. The 100-, 300-, and 500-update results select the minimum validation objective within their respective trajectory prefixes. This avoids changing the first 100 minibatch updates or restarting the longer schedules.","",f"Exact Phase B prefix verification: `{prefix['first_100_updates_exact_match_phase_b']}` (maximum differences: train loss {prefix['train_loss_max_abs_difference_first_100']:.3g}, validation objective {prefix['validation_max_abs_difference_iterations_0_to_100']:.3g}, gradient norm {prefix['gradient_norm_max_abs_difference_first_100']:.3g}).","","## Validation-selected checkpoints","","| Budget | Selected iteration | Best validation MSE | Final validation MSE at budget | Full train-pool MSE at selected checkpoint | Validation MSE at selected checkpoint |","|---:|---:|---:|---:|---:|---:|"]
    for b in BUDGETS:
        s=selection[str(b)];vm=val_metrics[str(b)]
        lines.append(f"| {b} | {s['selected_best_validation_iteration']} | {s['best_validation_objective']:.6f} | {s['final_validation_objective_at_budget']:.6f} | {vm['train_full_pool']['mse']:.6f} | {vm['validation_full_pool']['mse']:.6f} |")
    lines += ["","## Test results","","| Budget | Mean P&L (SE) | 95% CI | Std | MSE / RMSE | CVaR95 / CVaR99 loss | Mean turnover (stock / variance / total) | Holding abs P95 (stock / variance) |","|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in BUDGETS:
        m=test_metrics[str(b)];h=m["holdings_turnover"]
        lines.append(f"| {b} | {m['mean_pnl']:.5f} ({m['mean_pnl_se']:.5f}) | [{m['mean_pnl_ci95'][0]:.5f}, {m['mean_pnl_ci95'][1]:.5f}] | {m['std_pnl']:.5f} | {m['mse']:.5f} / {m['rmse']:.5f} | {m['cvar95_loss']:.5f} / {m['cvar99_loss']:.5f} | {h['stock_horizon_turnover_mean']:.3f} / {h['variance_swap_horizon_turnover_mean']:.3f} / {h['total_horizon_turnover_mean']:.3f} | {h['stock_abs']['p95']:.3f} / {h['variance_swap_abs']['p95']:.3f} |")
    lines += ["","## Paired test P&L differences","","| Difference | Mean | SE | 95% CI |","|---|---:|---:|---:|"]
    for p in paired_rows:lines.append(f"| {p['comparison']} | {p['mean_difference']:.6f} | {p['se']:.6f} | [{p['ci95'][0]:.6f}, {p['ci95'][1]:.6f}] |")
    first=hist["val_objective"][0];last=hist["val_objective"][-1]
    lines += ["","## Stability and convergence interpretation","",f"Across the full 500 updates, validation objective moved from {first:.5f} to {last:.5f}; the detailed 10-update sequence and best-prefix checkpoints are in `training_history.json` and `selection.json`. Gradient norm P50/P95/max were {np.quantile(grads,.5):.4f}/{np.quantile(grads,.95):.4f}/{np.max(grads):.4f}; clipping was disabled. Validation holding quantiles and turnover/adjacent-date changes at every checkpoint are in `validation_holding_quantiles_by_iteration.json` and `validation_turnover_by_iteration.json`.","","The 100/300/500 curves and selected-checkpoint metrics—not test outcomes—determine whether longer fitting helped. Compare selected train and validation MSE for evidence of a widening gap; compare holdings and turnover alongside MSE so improvements are not attributed to larger positions alone. Test metrics are reported only after all three validation selections were frozen. This remains one-seed pilot evidence and does not establish robustness.","","## Artifacts","","- `config.yaml`, `seeds.json`, `hardware.json`","- `training_history.json`, `loss_curves.png`, `phase_b_prefix_verification.json`","- `checkpoints/budget_*/best.pt` and `last.pt`","- `selection.json`, `selected_train_validation_metrics.json`","- `gradient_diagnostics.json`, `holding_growth.png`, `validation_turnover_by_iteration.json`","- `test_metrics.json`, `test_pathwise_results.npz`, `test_pnl_distributions.png`","- `test_mse_turnover.png`, `baseline_comparison.png`","","No Stage 5–7 artifacts were overwritten; no additional seeds or larger path pools were used.",""]
    (OUT/"report.md").write_text("\n".join(lines))

if __name__=="__main__":main()
