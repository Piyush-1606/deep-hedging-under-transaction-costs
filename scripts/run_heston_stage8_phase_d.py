"""Stage 8D controlled learning-rate and plateau-scheduler comparison."""
from __future__ import annotations
import hashlib,json,os,platform,time
from itertools import combinations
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
OUT=ROOT/"results"/"heston_stage8_training"/"phase_d_learning_rate"
SEED=314159
N_STEPS=30
SCHEDULER={"name":"reduce_on_plateau","monitor":"full_validation_mse","mode":"min","patience":3,"factor":0.5,"min_lr":0.000125,"validation_frequency":10,"cooldown":1,"threshold":0.0001,"threshold_mode":"rel","eps":1e-8}
CANDIDATES={"fixed_0p005":{"lr":.005,"lr_scheduler":None},"fixed_0p0025":{"lr":.0025,"lr_scheduler":None},"fixed_0p001":{"lr":.001,"lr_scheduler":None},"plateau_from_0p005":{"lr":.005,"lr_scheduler":{k:v for k,v in SCHEDULER.items() if k not in ("monitor","mode","validation_frequency")}}}

def new_model():
    torch.manual_seed(SEED)
    return DeepHedge(N_STEPS,2,2,recurrent=True,output_scale=(1.,25.),recurrent_scale=(1.,25.),normalization="layernorm")

def evaluate(S,delta,Z,q):
    result=terminal_pnl_breakdown(torch.as_tensor(S,dtype=torch.float64),torch.as_tensor(delta,dtype=torch.float64),torch.as_tensor(Z,dtype=torch.float64),q,0.,liquidate_at_T=False)
    pnl=result["pnl"].numpy();n=len(pnl);se=float(pnl.std(ddof=1)/np.sqrt(n));d=np.asarray(delta);absolute=np.abs(d)
    prev=np.concatenate([np.zeros_like(d[:,:1]),d[:,:-1]],axis=1);turns=np.abs(d-prev).sum(axis=1)
    step=np.abs(d[:,1:]-d[:,:-1])
    def qstats(a):return {"p50":float(np.quantile(a,.5)),"p95":float(np.quantile(a,.95)),"p99":float(np.quantile(a,.99)),"max":float(a.max())}
    hold={"stock_abs":qstats(absolute[:,:,0]),"variance_swap_abs":qstats(absolute[:,:,1]),"stock_horizon_turnover_mean":float(turns[:,0].mean()),"variance_swap_horizon_turnover_mean":float(turns[:,1].mean()),"total_horizon_turnover_mean":float(turns.sum(axis=1).mean()),"consecutive_stock_change_abs":qstats(step[:,:,0]),"consecutive_variance_swap_change_abs":qstats(step[:,:,1])}
    return {"n":n,"mean_pnl":float(pnl.mean()),"mean_pnl_se":se,"mean_pnl_ci95":[float(pnl.mean()-1.96*se),float(pnl.mean()+1.96*se)],"std_pnl":float(pnl.std(ddof=1)),"mse":float(np.mean(pnl**2)),"rmse":float(np.sqrt(np.mean(pnl**2))),"cvar95_loss":float(empirical_cvar(torch.as_tensor(-pnl),.95)),"cvar99_loss":float(empirical_cvar(torch.as_tensor(-pnl),.99)),"mean_cost":float(result["costs"].mean()),"holdings_turnover":hold,"pnl_paths":pnl}

def predict(net,S,V,s0,b):
    features=make_features_heston(torch.as_tensor(S,dtype=torch.float32),torch.as_tensor(V,dtype=torch.float32),s0,b)
    net.eval()
    with torch.no_grad():return np.concatenate([net(features[i:i+512]).cpu().numpy() for i in range(0,len(S),512)])

def main():
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    base=yaml.safe_load((PHASE_B/"config.yaml").read_text());q=float(base["p0"]);s0=float(base["s0"]);K=float(base["strike"]);b=float(base["heston"]["b"])
    with np.load(PHASE_B/"train_validation_paths.npz") as f:S_tr=f["S_train"].copy();V_tr=f["V_train"].copy();S_val=f["S_val"].copy();V_val=f["V_val"].copy()
    Z_tr=np.maximum(S_tr[:,-1,0]-K,0.);Z_val=np.maximum(S_val[:,-1,0]-K,0.)
    ft=make_features_heston(torch.as_tensor(S_tr,dtype=torch.float32),torch.as_tensor(V_tr,dtype=torch.float32),s0,b)
    fv=make_features_heston(torch.as_tensor(S_val,dtype=torch.float32),torch.as_tensor(V_val,dtype=torch.float32),s0,b)
    Ztr=torch.as_tensor(Z_tr,dtype=torch.float32);Zval=torch.as_tensor(Z_val,dtype=torch.float32)
    hardware={"python":platform.python_version(),"platform":platform.platform(),"processor":platform.processor(),"cpu_count":os.cpu_count(),"torch":torch.__version__,"numpy":np.__version__,"device":"cpu"}
    cfg={**base,"run_name":"phase_d_learning_rate","seed":SEED,"split_seeds":{"train":SEED,"val":SEED,"test":SEED},"n_iters":500,"eval_every":10,"batch_size":256,"risk":"mse","p0":q,"cost_eps":0.,"position_reg":0.,"turnover_reg":0.,"normalization":"layernorm","recurrent_scale":[1.,25.],"output_scale":[1.,25.],"record_batch_sequence_hash":True,"candidate_configs":CANDIDATES,"scheduler_documentation":SCHEDULER}
    (OUT/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False));(OUT/"seeds.json").write_text((PHASE_B/"seeds.json").read_text());(OUT/"hardware.json").write_text(json.dumps(hardware,indent=2))
    np.savez_compressed(OUT/"train_validation_paths.npz",S_train=S_tr,V_train=V_tr,S_val=S_val,V_val=V_val)
    all_hist={};nets={};val_metric={};best_info={};snap_root=OUT/"snapshots"
    for label,spec in CANDIDATES.items():
        run=OUT/"training_runs"/label
        run_cfg={**cfg,"run_name":label,"lr":spec["lr"],"lr_scheduler":spec["lr_scheduler"],"results_dir":str(OUT/"training_runs"),"checkpoints_dir":str(OUT/"checkpoints"),"checkpoint_snapshots_dir":str(snap_root/label)}
        print(f"Training {label}: lr={spec['lr']}, scheduler={bool(spec['lr_scheduler'])}",flush=True)
        net=new_model();best,_,hist=train(net,torch.as_tensor(S_tr,dtype=torch.float32),ft,Ztr,torch.as_tensor(S_val,dtype=torch.float32),fv,Zval,run_cfg)
        all_hist[label]=hist;nets[label]=best
        raw=(OUT/"training_runs"/label/"history.json").read_text();(OUT/f"history_{label}.json").write_text(raw)
        seq_hash=hist["batch_sequence_sha256"]
        idx=int(np.argmin(hist["val_objective"]));iteration=int(hist["eval_iteration"][idx])
        ckpt=OUT/"checkpoints"/label/"best.pt";payload=torch.load(ckpt,map_location="cpu",weights_only=False)
        clone=new_model();loaded=load_checkpoint(ckpt,clone)
        torch.testing.assert_close(best(fv[:64]),clone(fv[:64]),rtol=0,atol=0)
        best_info[label]={"learning_rate_initial":spec["lr"],"scheduler":spec["lr_scheduler"],"selected_iteration":iteration,"best_validation_objective":float(hist["best_val_objective"]),"final_validation_objective":float(hist["val_objective"][-1]),"checkpoint_payload_iteration":int(payload["iteration"]),"checkpoint_iteration_matches":int(payload["iteration"])==iteration,"restored_outputs_exact":True,"batch_sequence_sha256":seq_hash,"actual_lr_min":float(min(hist["learning_rate"])),"actual_lr_max":float(max(hist["learning_rate"]))}
        delta=predict(best,S_val,V_val,s0,b);met=evaluate(S_val,delta,Z_val,q);met.pop("pnl_paths")
        train_delta=predict(best,S_tr,V_tr,s0,b);train_met=evaluate(S_tr,train_delta,Z_tr,q);met["train_mse"]=train_met["mse"];val_metric[label]=met
    hashes={v["batch_sequence_sha256"] for v in best_info.values()}
    if len(hashes)!=1:raise RuntimeError("candidates did not use the same minibatch-index sequence")
    (OUT/"training_histories.json").write_text(json.dumps(all_hist,indent=2))
    (OUT/"validation_metrics.json").write_text(json.dumps(val_metric,indent=2))
    # Selection is based only on each candidate's full validation MSE.
    winner=min(best_info,key=lambda name:best_info[name]["best_validation_objective"])
    selection={"criterion":"lowest best full-validation MSE among the four predeclared candidates","validation_winner":winner,"validation_winner_value":best_info[winner]["best_validation_objective"],"candidate_checkpoints":best_info,"same_batch_index_sequence":True,"batch_index_sequence_sha256":next(iter(hashes)),"test_used_for_selection":False}
    (OUT/"selection_frozen.json").write_text(json.dumps(selection,indent=2))
    # Per-evaluation validation holding/turnover trajectories for all candidates.
    diagnostics={}
    for label in CANDIDATES:
        rows={};snapdir=snap_root/label
        for it in all_hist[label]["eval_iteration"]:
            net=new_model();load_checkpoint(snapdir/f"iteration_{it:06d}.pt",net)
            d=predict(net,S_val,V_val,s0,b);r=evaluate(S_val,d,Z_val,q)
            rows[str(it)]={"validation_mse":r["mse"],"holdings_turnover":r["holdings_turnover"]}
        diagnostics[label]=rows
    (OUT/"validation_stability_diagnostics.json").write_text(json.dumps(diagnostics,indent=2))
    gradients={k:{"norm_p50_p95_max":[float(v) for v in np.quantile(h["grad_norm"],[.5,.95,1.])],"max_component_abs":float(max(h["grad_max_abs"])),"finite":bool(np.isfinite(h["grad_norm"]).all()),"norm_by_update":h["grad_norm"],"max_abs_by_update":h["grad_max_abs"],"lr_by_update":h["learning_rate"],"lr_at_validation":h["learning_rate_at_eval"],"eval_iterations":h["eval_iteration"],"clipping_enabled":False} for k,h in all_hist.items()}
    (OUT/"optimization_diagnostics.json").write_text(json.dumps(gradients,indent=2))

    # Freeze validation choices before opening test arrays.
    (OUT/"test_selection_gate.json").write_text(json.dumps({"validation_selection_frozen":True,"validation_winner":winner,"test_opened_after_selection":True},indent=2))
    with np.load(PHASE_B/"test_paths.npz") as ftest:S_test=ftest["S_test"].copy();V_test=ftest["V_test"].copy();Z_test=ftest["Z_test"].copy()
    fingerprint=json.loads((PHASE_B/"test_path_fingerprint.json").read_text())
    sha=hashlib.sha256(np.ascontiguousarray(S_test).view(np.uint8)).hexdigest()
    if sha!=fingerprint["sha256_S"]:raise RuntimeError("common independent test pool fingerprint mismatch")
    test_rows={};pnls={};deltas={}
    for label,net in nets.items():
        d=predict(net,S_test,V_test,s0,b);r=evaluate(S_test,d,Z_test,q);pnls[label]=r.pop("pnl_paths");deltas[label]=d;test_rows[label]=r
    paired_rows=[{"left":a,"right":b,**paired(pnls[a],pnls[b])} for a,b in combinations(CANDIDATES,2)]
    (OUT/"test_metrics.json").write_text(json.dumps({"test_paths":len(Z_test),"source":"common independent Phase B test pool, read only after validation selection froze","metrics_by_candidate":test_rows,"paired_pathwise_differences":paired_rows},indent=2))
    np.savez_compressed(OUT/"test_pathwise_results.npz",**{f"pnl_{k}":v for k,v in pnls.items()},**{f"delta_{k}":v for k,v in deltas.items()})
    make_plots(all_hist,diagnostics,test_rows,pnls)
    (OUT/"runtime.json").write_text(json.dumps({"elapsed_seconds":time.perf_counter()-started,"hardware":hardware},indent=2))
    report(all_hist,best_info,val_metric,test_rows,paired_rows,diagnostics,winner)
    print((OUT/"report.md").read_text())

def paired(a,b):
    d=np.asarray(a)-np.asarray(b);se=float(d.std(ddof=1)/np.sqrt(d.size));return {"mean_difference":float(d.mean()),"se":se,"ci95":[float(d.mean()-1.96*se),float(d.mean()+1.96*se)],"std_difference":float(d.std(ddof=1))}

def make_plots(histories,diag,test,pnls):
    fig,axs=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for name,h in histories.items():
        tr=np.asarray(h["train_loss"]);smooth=np.convolve(tr,np.ones(10)/10,mode="valid")
        axs[0].plot(np.arange(10,len(tr)+1),smooth,label=name);axs[1].plot(h["eval_iteration"],h["val_objective"],marker="o",label=name)
    axs[0].set_ylabel("Train 10-update mean MSE");axs[1].set(xlabel="Update",ylabel="Full validation MSE");axs[0].legend();axs[1].legend();fig.tight_layout();fig.savefig(OUT/"loss_curves.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for name,h in histories.items():axs[0].plot(np.arange(1,len(h["learning_rate"])+1),h["learning_rate"],label=name);axs[1].plot(np.arange(1,len(h["grad_norm"])+1),h["grad_norm"],label=name)
    axs[0].set_ylabel("Learning rate");axs[1].set(xlabel="Update",ylabel="Gradient norm");axs[0].legend();axs[1].legend();fig.tight_layout();fig.savefig(OUT/"learning_rate_gradient.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for name,rows in diag.items():
        it=np.asarray([int(k) for k in rows]);
        for j,key in enumerate(("stock_abs","variance_swap_abs")):
            p95=[rows[str(k)]["holdings_turnover"][key]["p95"] for k in it];axs[j].plot(it,p95,marker=".",label=name)
    axs[0].set_ylabel("Stock |holding| P95");axs[1].set(xlabel="Update",ylabel="Variance-swap |holding| P95");axs[0].legend();axs[1].legend();fig.tight_layout();fig.savefig(OUT/"holding_stability.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));pooled=np.concatenate(list(pnls.values()));lim=np.quantile(pooled,[.005,.995])
    for name,v in pnls.items():ax.hist(v,bins=60,density=True,histtype="step",label=name,range=tuple(lim))
    ax.set(xlabel="Test terminal P&L",ylabel="Density",title="Common-path test P&L");ax.legend();fig.tight_layout();fig.savefig(OUT/"test_pnl_distributions.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));names=list(test);ax.scatter([test[n]["holdings_turnover"]["total_horizon_turnover_mean"] for n in names],[test[n]["mse"] for n in names])
    for n in names:ax.annotate(n,(test[n]["holdings_turnover"]["total_horizon_turnover_mean"],test[n]["mse"]),fontsize=7)
    ax.set(xlabel="Mean total horizon turnover",ylabel="Test MSE",title="Risk versus turnover");fig.tight_layout();fig.savefig(OUT/"test_mse_vs_turnover.png",dpi=160);plt.close(fig)

def report(histories,best_info,val_metrics,test,paired_rows,diag,winner):
    lines=["# Stage 8D learning-rate comparison","","One controlled seed and one fixed 500-update budget were used for every candidate. The Phase B path pools, model initialization, minibatch size/index sequence, architecture, optimizer, and objective were held fixed. The scheduler candidate's only additional control is the documented ReduceLROnPlateau schedule.","",f"Validation-only winner: **{winner}**, best validation MSE {best_info[winner]['best_validation_objective']:.6f}. Test data was opened only after all per-candidate validation checkpoints and the validation-only winner were frozen.","","## Optimization and validation results","","| Candidate | Initial LR | Scheduler | Best update | Best validation MSE | Final validation MSE | Final train minibatch MSE | Gradient P50/P95/max | Actual LR range |","|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for name,h in histories.items():
        idx=int(np.argmin(h["val_objective"]));g=np.asarray(h["grad_norm"]);scheduler="ReduceLROnPlateau" if h["config"].get("lr_scheduler") else "None"
        lines.append(f"| {name} | {h['config']['lr']:.4g} | {scheduler} | {h['eval_iteration'][idx]} | {h['val_objective'][idx]:.6f} | {h['val_objective'][-1]:.6f} | {h['train_loss'][-1]:.6f} | {np.quantile(g,.5):.3f}/{np.quantile(g,.95):.3f}/{g.max():.3f} | {min(h['learning_rate']):.6g}–{max(h['learning_rate']):.6g} |")
    lines += ["","## Selected-checkpoint validation position diagnostics","","| Candidate | Full train MSE | Validation MSE | Train–validation gap | Turnover stock / variance / total | Stock abs P50/P95/max | Variance-swap abs P50/P95/max | Consecutive-date change P95 stock / variance |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in val_metrics.items():
        h=r["holdings_turnover"];gap=r["mse"]-r["train_mse"]
        lines.append(f"| {name} | {r['train_mse']:.5f} | {r['mse']:.5f} | {gap:.5f} | {h['stock_horizon_turnover_mean']:.2f} / {h['variance_swap_horizon_turnover_mean']:.2f} / {h['total_horizon_turnover_mean']:.2f} | {h['stock_abs']['p50']:.3f}/{h['stock_abs']['p95']:.3f}/{h['stock_abs']['max']:.3f} | {h['variance_swap_abs']['p50']:.2f}/{h['variance_swap_abs']['p95']:.2f}/{h['variance_swap_abs']['max']:.2f} | {h['consecutive_stock_change_abs']['p95']:.3f} / {h['consecutive_variance_swap_change_abs']['p95']:.2f} |")
    lines += ["","## Selected-checkpoint test metrics","","| Candidate | Test MSE / RMSE | Std P&L | Mean P&L (SE), 95% CI | CVaR95 / 99 | Turnover stock / variance / total | Stock abs P50/P95/max | Variance-swap abs P50/P95/max |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in test.items():
        h=r["holdings_turnover"]
        lines.append(f"| {name} | {r['mse']:.5f} / {r['rmse']:.5f} | {r['std_pnl']:.5f} | {r['mean_pnl']:.5f} ({r['mean_pnl_se']:.5f}), [{r['mean_pnl_ci95'][0]:.5f}, {r['mean_pnl_ci95'][1]:.5f}] | {r['cvar95_loss']:.5f} / {r['cvar99_loss']:.5f} | {h['stock_horizon_turnover_mean']:.2f} / {h['variance_swap_horizon_turnover_mean']:.2f} / {h['total_horizon_turnover_mean']:.2f} | {h['stock_abs']['p50']:.3f}/{h['stock_abs']['p95']:.3f}/{h['stock_abs']['max']:.3f} | {h['variance_swap_abs']['p50']:.2f}/{h['variance_swap_abs']['p95']:.2f}/{h['variance_swap_abs']['max']:.2f} |")
    lines += ["","## Paired test P&L differences","","| Difference | Mean | SE | 95% CI |","|---|---:|---:|---:|"]
    for p in paired_rows:lines.append(f"| {p['left']} minus {p['right']} | {p['mean_difference']:.6f} | {p['se']:.6f} | [{p['ci95'][0]:.6f}, {p['ci95'][1]:.6f}] |")
    lines += ["","## Interpretation","","The primary learning-rate comparison is validation MSE; test scores do not choose the candidate. Compare the validation and test holding/turnover tables with MSE: a lower hedging error accompanied by substantially larger variance-swap positions and turnover is not an unqualified stability improvement. The complete validation-time holding and turnover trajectories are retained in `validation_stability_diagnostics.json`.","","## Scheduler configuration","",json.dumps(SCHEDULER,indent=2),"","## Artifacts","","- `config.yaml`, `training_histories.json`, `history_*.json`","- `optimization_diagnostics.json`, `validation_metrics.json`, `validation_stability_diagnostics.json`","- `selection_frozen.json`, `checkpoints/`, `snapshots/`","- `test_metrics.json`, `test_pathwise_results.npz`","- `loss_curves.png`, `learning_rate_gradient.png`, `holding_stability.png`","- `test_pnl_distributions.png`, `test_mse_vs_turnover.png`","","This is one-seed pilot evidence. No path count was increased and no Stage 5–8C artifact was overwritten.",""]
    (OUT/"report.md").write_text("\n".join(lines))

if __name__=="__main__":main()
