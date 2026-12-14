#!/usr/bin/env python3
"""Manifeste modèles manquants repro v8 (13/12 13:30) : comp_stack exige
qwen2 hidden 3584 (Qwen2.5-7B) et qwen3 hidden 2560 (Qwen3-4B-base),
absents du manifeste principal (seuls 8b/14b/embedding/qwen2.5-14b stagés)
alors qu'ils sont dans model_sources du kernel-metadata.json.
Destination /tmp (lieu /Data plein à 99 %, 8 Go libres) ; x_run_v8.sh
symlinke ensuite dans l'arbre input. Sortie : repro-v8-manifest-extra-models.tsv"""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
sys.path.insert(0, "/home/hatch/workspace/hackathon-llm/venv/lib/python3.12/site-packages")
from dynamic_credentials import dynamic_credential_entry

WS = Path("/home/hatch/workspace/hackathon-llm")
TSV = WS / "repro-v8-manifest-extra-models.tsv"
MODELS = [
    ("qwen-lm", "qwen2.5", "Transformers", "7b", 1),
    ("qwen-lm", "qwen-3", "Transformers", "4b-base", 1),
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
                dest = f"/tmp/ntl-repro-v8/models-extra/{model}/{fw}/{inst}/{ver}"
                print(f"model {ref}: {len(resp.files)} fichiers, {total/1e9:.1f} Go", flush=True)
                out.write(f"model\t{ref}\t{url}\t{total}\t{dest}\n")
                out.flush()
    print(f"DONE extra-models -> {TSV}")


if __name__ == "__main__":
    main()
