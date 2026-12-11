#!/usr/bin/env python3
"""URL signées par fichier pour les 4 datasets sans bundle zip (404 'No gcs url found').
Sortie : repro-v8-manifest-perfile.tsv — file|<slug>|<url>|<size>|<destfile>
Prudent : 2 workers, retry 429 avec backoff. Reprise sur le TSV existant.
Exclut qwen38-mixed-tail8 (30 Go, aucune référence dans le notebook — à récupérer si le run l'exige).
"""
import json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import dynamic_credential_entry

WS = Path("/home/hatch/workspace/hackathon-llm")
TSV = WS / "repro-v8-manifest-perfile.tsv"
BASE = "https://www.kaggle.com/api/v1"
SIGNED = dynamic_credential_entry("custom.kaggle")["surrogate"]
SLUGS = [
    "dhruvtibarewal/nlm-l24-adapters",
    "lightningv08/ntl-olmo2-native24-final-inference-assets",
    "nishantdahal/ntl-handwriting-blend",
    "pjmathematician/ultrabert-380m-ntl",
]
SKIP_PREFIX = ["qwen38-mixed-tail8/"]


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
                time.sleep(30 * (attempt + 1))
                continue
            return ("ERROR", f"{e.code} {body}")
    return ("ERROR", "retries exhausted")


def one(job):
    slug, name, size = job
    kind, val = signed_url(f"datasets/download/{slug}?file_name={urllib.parse.quote(name)}")
    dest = f"/Data/ntl-repro-v8/kaggle/input/{slug.split('/')[-1]}/{name}"
    return {"slug": slug, "name": name, "size": size, "url": val if kind == "REDIRECT" else None,
            "error": val if kind == "ERROR" else None, "dest": dest}


def main():
    done = set()
    if TSV.exists():
        for line in TSV.read_text().splitlines():
            p = line.split("\t")
            if len(p) >= 2:
                done.add((p[1], p[4]))
    jobs = []
    for slug in SLUGS:
        d = json.loads((WS / "repro-v8-datasets" / (slug.replace("/", "_") + ".json")).read_text())
        for f in d["files"]:
            name = f["name"]
            if any(name.startswith(p) for p in SKIP_PREFIX):
                continue
            dest = f"/Data/ntl-repro-v8/kaggle/input/{slug.split('/')[-1]}/{name}"
            if (slug, dest) not in done:
                jobs.append((slug, name, f.get("totalBytes", 0)))
    print(f"{len(jobs)} URLs par fichier à générer", flush=True)
    n_ok = n_err = 0
    with open(TSV, "a") as out, ThreadPoolExecutor(max_workers=2) as ex:
        for e in ex.map(one, jobs):
            if e.get("url"):
                out.write(f"file\t{e['slug']}\t{e['url']}\t{e['size']}\t{e['dest']}\n")
                out.flush()
                n_ok += 1
            else:
                print(f"  ERR {e['slug']}/{e['name']}: {e.get('error')}", flush=True)
                n_err += 1
            if (n_ok + n_err) % 100 == 0:
                print(f"  {n_ok+n_err}/{len(jobs)} ok={n_ok} err={n_err}", flush=True)
    print(f"DONE per-file: ok={n_ok} err={n_err}")


if __name__ == "__main__":
    main()
