#!/usr/bin/env python3
"""Manifeste retry gennaria (13/12) : URLs fraîches pour les refs dont les
URLs signées du manifeste principal avaient expiré le 11/12 09:42 UTC
(ExpiredToken) — 3 modèles qwen-lm + 7 kernels lucasboesen, échec constaté
sur gennaria le 12/12 22:03-23:40. Sortie : repro-v8-manifest-retry-gennaria.tsv
(même format que repro-v8-manifest.tsv, consommé par x_fetch_v2.sh)."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
sys.path.insert(0, "/home/hatch/workspace/hackathon-llm/venv/lib/python3.12/site-packages")
from dynamic_credentials import dynamic_credential_entry

WS = Path("/home/hatch/workspace/hackathon-llm")
TSV = WS / "repro-v8-manifest-retry-gennaria.tsv"

MODELS = [
    ("qwen-lm", "qwen-3", "Transformers", "8b-base", 1),
    ("qwen-lm", "qwen-3", "Transformers", "14b-base", 1),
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

    with open(TSV, "w") as out:
        with api.build_kaggle_client() as kaggle:
            for owner, model, fw, inst, ver in MODELS:
                ref = f"{owner}/{model}/{fw}/{inst}/{ver}"
                req = ApiListModelInstanceVersionFilesRequest()
                req.owner_slug = owner
                req.model_slug = model
                req.framework = api.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, fw)
                req.instance_slug = inst
                req.version_number = ver
                resp = kaggle.models.model_api_client.list_model_instance_version_files(req)
                total = sum(getattr(f, "size", 0) or 0 for f in resp.files)
                dreq = ApiDownloadModelInstanceVersionRequest()
                dreq.owner_slug = owner
                dreq.model_slug = model
                dreq.framework = api.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, fw)
                dreq.instance_slug = inst
                dreq.version_number = ver
                redir = kaggle.models.model_api_client.download_model_instance_version(dreq)
                url = getattr(redir, "url", None) or getattr(redir, "redirect_url", None) or str(redir)
                dest = f"/Data/ntl-repro-v8/kaggle/input/{model}/{fw}/{inst}/{ver}"
                print(f"model {ref}: {len(resp.files)} fichiers, {total/1e9:.1f} Go", flush=True)
                out.write(f"model\t{ref}\t{url}\t{total}\t{dest}\n")
                out.flush()
            for kslug in KERNELS:
                owner, kname = kslug.split("/")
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
    print(f"DONE retry -> {TSV}")


if __name__ == "__main__":
    main()
