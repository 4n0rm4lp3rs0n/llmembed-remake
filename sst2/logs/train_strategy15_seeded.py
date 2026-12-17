
import argparse,random,runpy,sys,time,json,os
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser()
p.add_argument("--dataset",choices=["r8","r52","sst2"],required=True)
p.add_argument("--epochs",type=int,required=True)
p.add_argument("--sigma",type=float,default=0.2)
p.add_argument("--batch-size",type=int,default=1024)
p.add_argument("--lr",type=float,default=1e-4)
p.add_argument("--seed",type=int,default=42)
a=p.parse_args()
random.seed(a.seed);np.random.seed(a.seed)
torch.manual_seed(a.seed)
if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
name=f"{a.dataset}_e{a.epochs}_s{a.sigma}_seed{a.seed}"
out=ROOT/"kaggle_runs"/name
out.mkdir(parents=True,exist_ok=True)
cp=out/"model_checkpoint.pt"
if cp.is_file():
    print("SKIP: checkpoint exists:",cp,flush=True)
    sys.exit(0)
sys.argv=[str(ROOT/"main.py"),"0",a.dataset,str(a.epochs),
          str(a.sigma),str(a.batch_size),str(a.lr)]
print("RUN",name,"COMMIT",os.environ.get("LLMEMBED_COMMIT","unknown"),flush=True)
if torch.cuda.is_available():torch.cuda.synchronize()
t0=time.perf_counter()
ns=runpy.run_path(str(ROOT/"main.py"),run_name="__main__")
if torch.cuda.is_available():torch.cuda.synchronize()
elapsed=time.perf_counter()-t0
model=ns["model"];optimizer=ns["optimizer"]
payload={"model_state_dict":model.state_dict(),
         "optimizer_state_dict":optimizer.state_dict(),
         "epochs":a.epochs,"sigma":a.sigma,"seed":a.seed,
         "batch_size":a.batch_size,"learning_rate":a.lr,"dataset":a.dataset}
tmp=out/"model_checkpoint.pt.partial"
torch.save(payload,tmp);os.replace(tmp,cp)
meta={"dataset":a.dataset,"epochs":a.epochs,"sigma":a.sigma,"seed":a.seed,
      "batch_size":a.batch_size,"learning_rate":a.lr,
      "elapsed_seconds":elapsed,"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
      "runtime_scope":"main.py load cached embeddings + train + final eval"}
(out/"run_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
print("TOTAL TRAIN+EVAL RUNTIME:",round(elapsed,2),"s",flush=True)
print("CHECKPOINT SAVED:",cp,flush=True)
