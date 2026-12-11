#!/usr/bin/env python3
"""Génère le manifeste TSV des 29 datasets v8 (zip complet par dataset, URL signée).
Sortie : repro-v8-manifest.tsv — dataset|<slug>|<url>|<size>|<destdir>
Lent et prudent : 1 appel / 5 s, retry 429 avec backoff. Reprise sur le TSV existant.
"""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import dynamic_credential_entry

WS = Path("/home/hatch/workspace/hackathon-llm")
TSV = WS / "repro-v8-manifest.tsv"
BASE = "https://www.kaggle.com/api/v1"
SIGNED = dynamic_credential_entry("custom.kaggle")["surrogate"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self):
        super().__init__()
        self.last_location = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.last_location = newurl
        raise RuntimeError(f"redirect {code}")


def signed_url(api_path, tries=8):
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
            body = e.read()[:100]
            if e.code == 429:
                wait = 30 * (attempt + 1)
                print(f"  429, attente {wait}s ...", flush=True)
                time.sleep(wait)
                continue
            return ("ERROR", f"{e.code} {body}")
    return ("ERROR", "retries exhausted")


def main():
    meta = json.loads((WS / "repo-nimda/nbs/kernel-metadata.json").read_text())
    done = {}
    if TSV.exists():
        for line in TSV.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                done[parts[1]] = line
    with open(TSV, "a") as out:
        for slug in meta.get("dataset_sources", []):
            if slug in done:
                print(f"SKIP {slug}", flush=True)
                continue
            d = json.loads((WS / "repro-v8-datasets" / (slug.replace("/", "_") + ".json")).read_text())
            size = d["totalBytes"]
            dest = f"/Data/ntl-repro-v8/kaggle/input/{slug.split('/')[-1]}"
            print(f"URL {slug} ({size/1e9:.1f} Go) ...", flush=True)
            kind, val = signed_url(f"datasets/download/{slug}")
            if kind != "REDIRECT" or not val:
                print(f"  ERR {slug}: {kind} {val}", flush=True)
                continue
            line = f"dataset\t{slug}\t{val}\t{size}\t{dest}"
            out.write(line + "\n")
            out.flush()
            print(f"  OK {slug}", flush=True)
            time.sleep(5)
    print("DONE datasets")


if __name__ == "__main__":
    main()
