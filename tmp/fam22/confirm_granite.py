#!/usr/bin/env python3
"""Confirmation granite_concat (2026-12-22, after primary PASS): fixed-weight
blends on FRESH k2 seeds base 80000 (gate used 70000 cross-fit), vs proxy and
exp2, plus direct comparison v51+0.02g vs exp2+0.05g. CPU portugal gate22."""
import csv
import numpy as np
CLASSES = ["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5",
 "claude-sonnet-5","gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash",
 "gemini-3.8-flash","glm-5.3","glm-5.3-flash","gpt-5.5","gpt-5.6-luna","gpt-5.6-sol",
 "gpt-5.6-terra","gpt-6-astra","kimi-k3","qwen3.8-max"]
rows = list(csv.DictReader(open("train.csv")))
y = np.array([CLASSES.index(r["model"]) for r in rows]); prompts=[r["prompt_id"] for r in rows]
folds=np.load("folds2.npy")
def ba(yy,pred): return float(np.mean([(pred[yy==c]==c).mean() for c in range(18) if (yy==c).any()]))
def normz(x):
    x=x.astype(np.float64); return (x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-6)
def load(n): return np.load(f"outputs/{n}").astype(np.float64)
bb=[(load("q14v5_honest_oof.npy"),3),(load("q8v5_honest_oof.npy"),2),(load("ll8v5_honest_oof.npy"),1),(load("modernbert_large_oof.npy"),1)]
backbones=sum(w*normz(x) for x,w in bb)/7.0
fam,glm=normz(load("466_fam_fmarg_deploy_oof.npy")),normz(load("glm_marginal_0.50_oof.npy"))
proxy=backbones+0.02671*fam+0.07963*glm
exp2=backbones+0.05*fam+0.16*glm
g=normz(np.load("frozen_oof/frozen_granite_concat_oof.npy"))
gc=normz(np.load("frozen_oof/frozen_granite_centred_oof.npy"))
def samples(base):
    out=[]
    for f in range(5):
        groups={}
        for r in np.where(folds==f)[0]: groups.setdefault(prompts[r],[]).append(r)
        gl=[np.array(v) for v in groups.values() if len(v)>=2]
        out.append([np.concatenate([np.random.default_rng(base+s).choice(gr,2,replace=False) for gr in gl]) for s in range(48)])
    return out
for base in (70000,80000,90000):
    S=samples(base)
    def k2(sig): 
        pf=[float(np.mean([ba(y[s],sig[s].argmax(1)) for s in S[f]])) for f in range(5)]
        return pf,float(np.mean(pf))
    print(f"base {base}")
    for name,sig in [("proxy",proxy),("exp2",exp2),
                     ("proxy+0.02g",proxy+0.02*g),("proxy+0.05g",proxy+0.05*g),
                     ("exp2+0.02g",exp2+0.02*g),("exp2+0.05g",exp2+0.05*g),("exp2+0.08g",exp2+0.08*g),
                     ("proxy+0.08gc",proxy+0.08*gc),("exp2+0.08gc",exp2+0.08*gc)]:
        pf,m=k2(sig); print(f"  {name:14s} k2 {m:.4f} pf {[round(x,4) for x in pf]} grouped {ba(y,sig.argmax(1)):.4f}")
