#!/usr/bin/env python3
"""Construit le manifeste de téléchargement pour la repro v8 (datasets + modèles + kernels).
Sortie : repro-v8-manifest.json — liste de {kind, url, dest, size}.
- datasets : URL signée par fichier (REST v1, surrogate), dest kaggle/input/<slug>/<fichier>
- modèles : URL de redirection tar.gz (gRPC, lib KaggleApi sans introspection), dest tar.gz puis extraction
- kernels : URL signée par fichier de sortie (gRPC list), dest kaggle/input/<kernel-slug>/<fichier>
Reprise : le manifeste existant est réutilisé (les entrées déjà présentes sont gardées).
"""
import json, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
sys.path.insert(0, "/home/hatch/workspace/hackathon-llm/venv/lib/python3.12/site-packages")
from dynamic_credentials import add_surrogate_to_request, dynamic_credential_entry

WS = Path("/home/hatch/workspace/hackathon-llm")
MANIFEST = WS / "repro-v8-manifest.json"
BASE = "https://www.kaggle.com/api/v1"
ALLOWED = ["www.kaggle.com", "kaggle.com", "api.kaggle.com"]
SIGNED = dynamic_credential_entry("custom.kaggle")["surrogate"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self):
        super().__init__()
        self.last_location = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.last_location = newurl
        raise RuntimeError(f"redirect {code}")


def signed_url(api_path, tries=6):
    """Renvoie l'URL signée (302) pour un chemin API v1. Retry avec backoff sur 429."""
    import time as _time
    url = BASE + "/" + api_path.lstrip("/")
    for attempt in range(tries):
        req = urllib.request.Request(url, method="GET")
        req.add_header("Accept", "application/json")
        req.add_header("Authorization", f"Bearer {SIGNED}")
        handler = NoRedirect()
        try:
            with urllib.request.build_opener(handler).open(req, timeout=60) as resp:
                return ("DIRECT", resp.headers.get("Content-Length"))
        except RuntimeError:
            return ("REDIRECT", handler.last_location)
        except urllib.error.HTTPError as e:
            body = e.read()[:120]
            if e.code == 429 and attempt < tries - 1:
                _time.sleep(2 ** attempt * 5)
                continue
            return ("ERROR", f"{e.code} {body}")
    return ("ERROR", "retries exhausted")


def dataset_entries(slug, files):
    out = []
    for f in files:
        name = f["name"]
        api = f"datasets/download/{slug}?file_name={urllib.parse.quote(name)}"
        out.append((slug, name, api, f.get("totalBytes", 0)))
    return out


def one_url(job):
    slug, name, api, size = job
    kind, val = signed_url(api)
    return {"kind": "dataset", "slug": slug, "name": name, "size": size,
            "url": val if kind == "REDIRECT" else None,
            "direct": kind == "DIRECT", "error": val if kind == "ERROR" else None}


def main():
    meta = json.loads((WS / "repo-nimda/nbs/kernel-metadata.json").read_text())
    manifest = []
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        # ne garder que les entrées valides (URL présente) ; les erreurs seront retentées
        manifest = [e for e in manifest if e.get("url")]
        have = {(e.get("slug"), e.get("name")) for e in manifest if e.get("kind") == "dataset"}
    else:
        have = set()
    jobs = []
    for slug in meta.get("dataset_sources", []):
        d = json.loads((WS / "repro-v8-datasets" / (slug.replace("/", "_") + ".json")).read_text())
        for job in dataset_entries(slug, d["files"]):
            if (job[0], job[1]) not in have:
                jobs.append(job)
    print(f"{len(jobs)} URLs signées à générer", flush=True)
    done, errs = 0, 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        for e in ex.map(one_url, jobs):
            manifest.append(e)
            done += 1
            if e.get("error"):
                errs += 1
                print(f"  ERR {e['slug']}/{e['name']}: {e['error']}", flush=True)
            if done % 200 == 0:
                MANIFEST.write_text(json.dumps(manifest, indent=1))
                print(f"  {done}/{len(jobs)} (erreurs {errs})", flush=True)
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    bad = [e for e in manifest if e.get("error") or not e.get("url")]
    print(f"DONE datasets: {len(manifest)} entrées, {len(bad)} en erreur/sans URL")
    print(f"taille totale datasets: {sum(e.get('size',0) for e in manifest)/1e9:.1f} Go")


if __name__ == "__main__":
    main()
