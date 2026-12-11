#!/usr/bin/env python3
"""Manifeste TSV : 5 modèles Kaggle (tar.gz) + 9 kernel_sources (fichiers de sortie).
Ajoute des lignes au TSV existant (repro-v8-manifest.tsv) :
  model|<ref>|<url>|<size>|<destdir>     (tar.gz à extraire dans destdir)
  kernel|<slug>|<url>|<size>|<destfile>  (fichier unique)
"""
import json, sys
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
sys.path.insert(0, "/home/hatch/workspace/hackathon-llm/venv/lib/python3.12/site-packages")
from dynamic_credentials import dynamic_credential_entry

WS = Path("/home/hatch/workspace/hackathon-llm")
TSV = WS / "repro-v8-manifest.tsv"

MODELS = [
    ("qwen-lm", "qwen-3", "Transformers", "8b-base", 1),
    ("qwen-lm", "qwen-3", "Transformers", "14b-base", 1),
    ("qwen-lm", "qwen2.5", "Transformers", "14b", 1),
    ("alexchilton", "llama-3-1-8b-base", "Transformers", "default", 1),
    ("qwen-lm", "qwen-3-embedding", "Transformers", "8b", 1),
]
KERNELS = [
    "lucasboesen/name-that-llm-glm4-9b-trunc25",
    "lucasboesen/name-that-llm-extract-encoders2",
    "lucasboesen/name-that-llm-electra-large-weights",
    "lucasboesen/name-that-llm-desklib-weights",
    "lucasboesen/name-that-llm-train-lora24-s7",
    "lucasboesen/name-that-llm-train-tokattn",
    "lucasboesen/name-that-llm-train-tokattn2",
    "vnton37nguyn/ntl-train-lora-qwen25-instyle",
    "estopadilla/ntl-glm-likelihood-train",
]


def main():
    surr = dynamic_credential_entry("custom.kaggle")["surrogate"]
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.config_values["token"] = surr
    api.config_values["username"] = "ivannkamdem"
    api.config_values["auth_method"] = "access_token"
    from kagglesdk.models.types.model_api_service import (
        ApiListModelInstanceVersionFilesRequest, ModelFramework,
        ApiDownloadModelInstanceVersionRequest)
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    done = set()
    if TSV.exists():
        for line in TSV.read_text().splitlines():
            p = line.split("\t")
            if len(p) >= 2:
                done.add((p[0], p[1]))

    with open(TSV, "a") as out:
        with api.build_kaggle_client() as kaggle:
            for owner, model, fw, inst, ver in MODELS:
                ref = f"{owner}/{model}/{fw}/{inst}/{ver}"
                if ("model", ref) in done:
                    print(f"SKIP model {ref}", flush=True)
                    continue
                # taille via la liste des fichiers
                req = ApiListModelInstanceVersionFilesRequest()
                req.owner_slug = owner
                req.model_slug = model
                req.framework = api.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, fw)
                req.instance_slug = inst
                req.version_number = ver
                resp = kaggle.models.model_api_client.list_model_instance_version_files(req)
                total = sum(getattr(f, "size", 0) or 0 for f in resp.files)
                # URL de téléchargement (redirection tar.gz)
                dreq = ApiDownloadModelInstanceVersionRequest()
                dreq.owner_slug = owner
                dreq.model_slug = model
                dreq.framework = api.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, fw)
                dreq.instance_slug = inst
                dreq.version_number = ver
                redir = kaggle.models.model_api_client.download_model_instance_version(dreq)
                url = getattr(redir, "url", None) or getattr(redir, "redirect_url", None) or str(redir)
                dest = f"/Data/ntl-repro-v8/kaggle/input/{model}/{fw}/{inst}/{ver}"
                print(f"model {ref}: {len(resp.files)} fichiers, {total/1e9:.1f} Go, url={str(url)[:80]}...", flush=True)
                out.write(f"model\t{ref}\t{url}\t{total}\t{dest}\n")
                out.flush()
            for kslug in KERNELS:
                owner, kname = kslug.split("/")
                if ("kernel", kslug) in done:
                    print(f"SKIP kernel {kslug}", flush=True)
                    continue
                req = ApiListKernelSessionOutputRequest()
                req.user_name = owner
                req.kernel_slug = kname
                resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
                files = resp.files or []
                print(f"kernel {kslug}: {len(files)} fichiers", flush=True)
                for item in files:
                    fname = getattr(item, "file_name", None)
                    url = getattr(item, "url", None)
                    size = getattr(item, "size", 0) or 0
                    dest = f"/Data/ntl-repro-v8/kaggle/input/{kname}/{fname}"
                    out.write(f"kernel\t{kslug}\t{url}\t{size}\t{dest}\n")
                out.flush()
    print("DONE modèles+kernels")


if __name__ == "__main__":
    main()
