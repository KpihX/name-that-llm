#!/usr/bin/env python3
"""Reader v3: full-CE LoRA training, all train rows/epoch, OOF logits per epoch.
Env: FOLD, ARM, EPOCHS, BS, LR_ADAPTER, LR_HEAD, LORA_R, FREEZE_LORA, SEED,
MAXLEN, WD, LABEL_SMOOTH, POOL_CSV (hidden-state layers), HEAD=linear|mlp,
QUANT=none|8bit|4bit, READER_ROOT, OUTDIR (default out3).
Outputs {OUTDIR}/{ARM}_f{FOLD}_ep{e}_logits.npy + meta json, final adapter dir.
"""
import json, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
os.environ.setdefault("DISABLE_KERNEL_MAPPING","1")
import numpy as np, pandas as pd, torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig
ROOT=Path(os.environ.get("READER_ROOT","/tmp/ntl/fam21"))
BASE=Path(os.environ.get("BASE_DIR",str(ROOT/"base")))
TARGETS=os.environ.get("TARGET_MODULES","q_proj,k_proj,v_proj,o_proj").split(",")
ARM=os.environ.get("ARM","fullce"); FOLD=int(os.environ["FOLD"])
EPOCHS=int(os.environ.get("EPOCHS","4")); BS=int(os.environ.get("BS","8"))
LR_A=float(os.environ.get("LR_ADAPTER","5e-5")); LR_H=float(os.environ.get("LR_HEAD","5e-4"))
R=int(os.environ.get("LORA_R","16")); SEED=int(os.environ.get("SEED","42"))
MAXLEN=int(os.environ.get("MAXLEN","384")); WD=float(os.environ.get("WD","0.01"))
LS=float(os.environ.get("LABEL_SMOOTH","0.0")); FREEZE=os.environ.get("FREEZE_LORA","0")=="1"
POOL=[int(x) for x in os.environ.get("POOL_CSV","3,5,8,10,15,21,26,31,35").split(",")]
HEAD=os.environ.get("HEAD","linear"); QUANT=os.environ.get("QUANT","none")
assert HEAD in ("linear","mlp") and QUANT in ("none","8bit","4bit")
# 2026-12-16 q14b OOM f0 (BS=4, 8bit, cap 80%): cap BS at 2 for 8bit backbones
if QUANT=="8bit" and BS>2:
    print(f"BS cap 8bit: {BS} -> 2 (OOM guard 2026-12-16)",flush=True); BS=2
CLASSES=["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5","claude-sonnet-5","gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash","glm-5.3","glm-5.3-flash","gpt-5.5","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra","gpt-6-astra","kimi-k3","qwen3.8-max"]
train=pd.read_csv(ROOT/"train.csv"); folds=np.load(ROOT/"folds.npy")
assert len(train)==2699 and folds.shape==(2699,)
y=np.array([CLASSES.index(m) for m in train["model"]]); texts=train["text"].astype(str).tolist()
rows=np.where(folds!=FOLD)[0]; held=np.where(folds==FOLD)[0]
OUT=ROOT/os.environ.get("OUTDIR","out3"); OUT.mkdir(parents=True,exist_ok=True)
torch.cuda.set_per_process_memory_fraction(0.80,0)
torch.manual_seed(SEED); np.random.seed(SEED)
cfg=AutoConfig.from_pretrained(str(BASE),local_files_only=True)
HIDDEN=int(cfg.hidden_size); NLAYERS=int(cfg.num_hidden_layers)
assert max(POOL)<=NLAYERS, (POOL,NLAYERS)
cfg.use_cache=False
tok=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side="right"
kw=dict(config=cfg,local_files_only=True,attn_implementation="sdpa")
if QUANT=="8bit":
    kw["quantization_config"]=BitsAndBytesConfig(load_in_8bit=True)
    kw["device_map"]={"":0}
elif QUANT=="4bit":
    kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
    kw["device_map"]={"":0}
try: model=AutoModel.from_pretrained(str(BASE),dtype=torch.bfloat16,**kw)
except TypeError: model=AutoModel.from_pretrained(str(BASE),torch_dtype=torch.bfloat16,**kw)
if QUANT!="none":
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
if not FREEZE:
    model=get_peft_model(model,LoraConfig(r=R,lora_alpha=2*R,lora_dropout=0.05,target_modules=TARGETS))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.enable_input_require_grads()
else:
    for p in model.parameters(): p.requires_grad=False
norms=torch.nn.ModuleList([torch.nn.LayerNorm(HIDDEN) for _ in POOL])
if HEAD=="mlp":
    head=torch.nn.Sequential(torch.nn.Linear(len(POOL)*HIDDEN,512),torch.nn.GELU(),
                             torch.nn.Dropout(0.1),torch.nn.Linear(512,18))
else:
    head=torch.nn.Linear(len(POOL)*HIDDEN,18)
if QUANT=="none": model.to("cuda:0")
norms.to("cuda:0"); head.to("cuda:0")
print(f"backbone hidden={HIDDEN} layers={NLAYERS} pool={POOL} head={HEAD} quant={QUANT}",flush=True)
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
        if ep==0 and s==0: print(f"STEP0_OK loss={float(ce):.4f} peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB targets={TARGETS}",flush=True)
    acc=score_held(ep); hist.append({"epoch":ep,"loss":float(np.mean(losses)),"held_acc":acc})
    json.dump({"arm":ARM,"fold":FOLD,"rows":held.tolist(),"classes":CLASSES,"pool":POOL,
               "epochs":EPOCHS,"bs":BS,"lr_adapter":LR_A,"lr_head":LR_H,"lora_r":R,"freeze":FREEZE,
               "seed":SEED,"label_smooth":LS,"wd":WD,"head":HEAD,"quant":QUANT,
               "hidden":HIDDEN,"layers":NLAYERS,"targets":TARGETS,"base":str(BASE),"hist":hist},
              open(OUT/f"{ARM}_f{FOLD}_meta.json","w"),indent=1)
# save final adapter+head
if not FREEZE:
    d=OUT/f"{ARM}_f{FOLD}_adapter"; d.mkdir(exist_ok=True); model.save_pretrained(str(d))
    from safetensors.torch import save_file
    save_file({**{f"head.{k}":v.detach().cpu().float() for k,v in head.state_dict().items()},
               **{f"norms.{i}.weight":nm.weight.detach().cpu().float() for i,nm in enumerate(norms)},
               **{f"norms.{i}.bias":nm.bias.detach().cpu().float() for i,nm in enumerate(norms)}},d/"heads.pt")
print(f"{ARM} fold{FOLD} DONE hist={hist}",flush=True)
