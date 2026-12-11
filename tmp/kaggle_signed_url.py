#!/usr/bin/env python3
"""Obtient l'URL signée de téléchargement Kaggle (sans télécharger le fichier).
Réutilise le mécanisme d'authentification du connecteur custom.kaggle (surrogate Bearer).
Usage : python3 kaggle_signed_url.py "datasets/download/<slug>?file_name=<name>"
Sortie : l'URL signée sur stdout (ou DIRECT si 200 sans redirection).
"""
import json
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request

BASE = "https://www.kaggle.com/api/v1"
ALLOWED = ["www.kaggle.com", "kaggle.com", "api.kaggle.com"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    last_location = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        NoRedirect.last_location = newurl
        raise RuntimeError(f"redirect refused ({code})")


def main():
    path = sys.argv[1]
    url = BASE + "/" + path.lstrip("/")
    request = urllib.request.Request(url, method="GET")
    request.add_header("Accept", "application/json")
    add_surrogate_to_request(request, "custom.kaggle", allowed_hosts=ALLOWED)
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=60) as resp:
            print(f"DIRECT status={resp.status} content-length={resp.headers.get('Content-Length')}")
    except RuntimeError:
        loc = NoRedirect.last_location
        if loc:
            print(loc)
        else:
            raise SystemExit("redirect without location")
    except urllib.error.HTTPError as e:
        print(f"HTTPError {e.code}: {e.read()[:300]}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
