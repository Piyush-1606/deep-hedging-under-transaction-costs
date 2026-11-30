"""Complete Phase D validation summaries/report without reopening test data."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_heston_stage8_phase_d import OUT,evaluate,predict,report
from deephedge.models.strategy import DeepHedge
from deephedge.train import load_checkpoint

def main():
    cfg=json.loads((OUT/"config.yaml").read_text()) if (OUT/"config.yaml").suffix==".json" else __import__("yaml").safe_load((OUT/"config.yaml").read_text())
    with np.load(OUT/"train_validation_paths.npz") as z:S_tr=z["S_train"].copy();V_tr=z["V_train"].copy();S_val=z["S_val"].copy();V_val=z["V_val"].copy()
    K=float(cfg["strike"]);s0=float(cfg["s0"]);b=float(cfg["heston"]["b"]);q=float(cfg["p0"])
    Ztr=np.maximum(S_tr[:,-1,0]-K,0.);Zval=np.maximum(S_val[:,-1,0]-K,0.)
    selection=json.loads((OUT/"selection_frozen.json").read_text());histories=json.loads((OUT/"training_histories.json").read_text());
    validation={}
    for name in histories:
        net=DeepHedge(30,2,2,recurrent=True,output_scale=(1.,25.),recurrent_scale=(1.,25.),normalization="layernorm")
        load_checkpoint(OUT/"checkpoints"/name/"best.pt",net)
        dval=predict(net,S_val,V_val,s0,b);v=evaluate(S_val,dval,Zval,q);v.pop("pnl_paths")
        dtr=predict(net,S_tr,V_tr,s0,b);t=evaluate(S_tr,dtr,Ztr,q);v["train_mse"]=t["mse"]
        validation[name]=v
    (OUT/"validation_metrics.json").write_text(json.dumps(validation,indent=2))
    test=json.loads((OUT/"test_metrics.json").read_text());paired=test["paired_pathwise_differences"]
    diagnostics=json.loads((OUT/"validation_stability_diagnostics.json").read_text())
    report(histories,selection["candidate_checkpoints"],validation,test["metrics_by_candidate"],paired,diagnostics,selection["validation_winner"])
    print(f"Updated report and validation full-pool metrics under {OUT}; test metrics were not recalculated.")

if __name__=="__main__":main()
