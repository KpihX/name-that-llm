#!/usr/bin/env python3
"""Reader v2: full-CE LoRA training, all train rows/epoch, OOF logits per epoch.
Env: FOLD, ARM (name), EPOCHS, BS (seq/step), LR_ADAPTER, LR_HEAD, LORA_R,
FREEZE_LORA=1 (head only), SEED, MAXLEN, WD, LABEL_SMOOTH, TRIPLET_W (margin weight, 0=off)
Outputs out2/{ARM}_f{FOLD}_ep{e}_logits.npy + meta json, final adapter dir.
"""
import json, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
os.environ.setdefault("DISABLE_KERNEL_MAPPING","1")
import numpy as np, pandas as pd, torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModel, AutoTokenizer
ROOT=Path(os.environ.get("READER8B_ROOT","/tmp/ntl/reader8b"))
ARM=os.environ.get("ARM","fullce"); FOLD=int(os.environ["FOLD"])
EPOCHS=int(os.environ.get("EPOCHS","4")); BS=int(os.environ.get("BS","8"))
LR_A=float(os.environ.get("LR_ADAPTER","5e-5")); LR_H=float(os.environ.get("LR_HEAD","5e-4"))
R=int(os.environ.get("LORA_R","16")); SEED=int(os.environ.get("SEED","42"))
MAXLEN=int(os.environ.get("MAXLEN","384")); WD=float(os.environ.get("WD","0.01"))
LS=float(os.environ.get("LABEL_SMOOTH","0.0")); FREEZE=os.environ.get("FREEZE_LORA","0")=="1"
POOL=[3,5,8,10,15,21,26,31,35]; HIDDEN=4096
CLASSES=["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5","claude-sonnet-5","gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash","glm-5.3","glm-5.3-flash","gpt-5.5","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra","gpt-6-astra","kimi-k3","qwen3.8-max"]
train=pd.read_csv(ROOT/"train.csv"); folds=np.load(ROOT/"folds.npy")
assert len(train)==2699 and folds.shape==(2699,)
y=np.array([CLASSES.index(m) for m in train["model"]]); texts=train["text"].astype(str).tolist()
rows=np.where(folds!=FOLD)[0]; held=np.where(folds==FOLD)[0]
OUT=ROOT/"out2"; OUT.mkdir(exist_ok=True)
torch.cuda.set_per_process_memory_fraction(0.80,0)
torch.manual_seed(SEED); np.random.seed(SEED)
cfg=AutoConfig.from_pretrained(str(ROOT/"base"),local_files_only=True)
assert cfg.hidden_size==4096 and cfg.num_hidden_layers==36
cfg.use_cache=False
tok=AutoTokenizer.from_pretrained(str(ROOT/"base"),local_files_only=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
tok.padding_side="right"
try: model=AutoModel.from_pretrained(str(ROOT/"base"),config=cfg,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa")
except TypeError: model=AutoModel.from_pretrained(str(ROOT/"base"),config=cfg,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa")
if not FREEZE:
    model=get_peft_model(model,LoraConfig(r=R,lora_alpha=2*R,lora_dropout=0.05,target_modules=["q_proj","k_proj","v_proj","o_proj"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.enable_input_require_grads()
else:
    for p in model.parameters(): p.requires_grad=False
norms=torch.nn.ModuleList([torch.nn.LayerNorm(HIDDEN) for _ in POOL])
head=torch.nn.Linear(len(POOL)*HIDDEN,18)
model.to("cuda:0"); norms.to("cuda:0"); head.to("cuda:0")
def feats(batch):
    enc=tok([texts[j] for j in batch],return_tensors="pt",padding=True,truncation=True,max_length=MAXLEN,add_special_tokens=False).to("cuda:0")
    hs=model(**enc,output_hidden_states=True,use_cache=False).hidden_states
    m=enc["attention_mask"].unsqueeze(-1).to(hs[POOL[0]].dtype)
    return torch.cat([nm(((hs[L]*m).sum(1)/m.sum(1).clamp(min=1)).float()) for L,nm in zip(POOL,norms)],-1)
def score_held(ep):
    model.eval(); norms.eval(); head.eval(); outs=[]; feats_out=[]
    with torch.no_grad():
        for s in range(0,len(held),16):
            z=feats(held[s:s+16]); outs.append(head(z).float().cpu().numpy()); feats_out.append(z.cpu().numpy())
    lg=np.concatenate(outs); np.save(OUT/f"{ARM}_f{FOLD}_ep{ep}_logits.npy",lg)
    if ep==EPOCHS-1: np.save(OUT/f"{ARM}_f{FOLD}_features.npy",np.concatenate(feats_out))
    acc=float((lg.argmax(1)==y[held]).mean())
    print(f"{ARM} fold{FOLD} ep{ep} held_acc={acc:.4f} peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB",flush=True)
    return acc
trainable=[p for p in model.parameters() if p.requires_grad]
groups=[]
if trainable: groups.append({"params":trainable,"lr":LR_A})
groups.append({"params":list(norms.parameters())+list(head.parameters()),"lr":LR_H})
opt=torch.optim.AdamW(groups,weight_decay=WD)
total_steps=EPOCHS*((len(rows)+BS-1)//BS)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[g["lr"] for g in groups],total_steps=total_steps,pct_start=0.05)
print(f"{ARM} fold{FOLD} epochs={EPOCHS} bs={BS} steps={total_steps} lora_r={R} freeze={FREEZE} lr_a={LR_A} lr_h={LR_H} seed={SEED}",flush=True)
hist=[]
for ep in range(EPOCHS):
    model.train(); norms.train(); head.train()
    rng=np.random.default_rng(SEED+1000*ep+FOLD); order=rows.copy(); rng.shuffle(order)
    losses=[]
    for s in range(0,len(order),BS):
        batch=order[s:s+BS]
        lp=torch.log_softmax(head(feats(batch)),1)
        tgt=torch.as_tensor(y[batch],device=lp.device)
        if LS>0:
            ce=-( (1-LS)*lp[torch.arange(len(batch)),tgt] + LS*lp.mean(1) ).mean()
        else:
            ce=-lp[torch.arange(len(batch)),tgt].mean()
        opt.zero_grad(); ce.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]],1.0)
        opt.step(); sched.step(); losses.append(float(ce))
    acc=score_held(ep); hist.append({"epoch":ep,"loss":float(np.mean(losses)),"held_acc":acc})
    json.dump({"arm":ARM,"fold":FOLD,"rows":held.tolist(),"classes":CLASSES,"pool":POOL,
               "epochs":EPOCHS,"bs":BS,"lr_adapter":LR_A,"lr_head":LR_H,"lora_r":R,"freeze":FREEZE,
               "seed":SEED,"label_smooth":LS,"wd":WD,"hist":hist},
              open(OUT/f"{ARM}_f{FOLD}_meta.json","w"),indent=1)
# save final adapter+head
if not FREEZE:
    d=OUT/f"{ARM}_f{FOLD}_adapter"; d.mkdir(exist_ok=True); model.save_pretrained(str(d))
    from safetensors.torch import save_file
    save_file({"head.weight":head.weight.detach().cpu().float(),"head.bias":head.bias.detach().cpu().float(),
               **{f"norms.{i}.weight":nm.weight.detach().cpu().float() for i,nm in enumerate(norms)},
               **{f"norms.{i}.bias":nm.bias.detach().cpu().float() for i,nm in enumerate(norms)}},d/"heads.pt")
print(f"{ARM} fold{FOLD} DONE hist={hist}",flush=True)
