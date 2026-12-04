# Lightweight smoke checks (`scripts/`)

Pure-stdlib `unittest`, no network, no GPU, no Kaggle credentials. They run in
seconds and are safe on the local workstation (orchestration-only machine).

```bash
# from ~/Labs/Pro/Kaggle/name-that-llm
./.venv/bin/python -m unittest discover -s tests -v
# or
make smoke-scripts
```

Coverage:

| File | Checked |
|:--|:--|
| `test_check_window.py` | `ZoneInfo('Europe/Paris')` aware datetimes, CET/CEST rules, naive-datetime regression, CLI JSON |
| `test_lb_target.py` | live CSV parsing/sorting/TOP3, CLI chatter prefix, missing column, CLI-error loud failure, atomic JSON output |
| `test_preflight_kaggle.py` | duplicate code hash, no diff, no CV gain, live TOP3, exact kernel title / canonical spelling / zero-PII metadata gate, hash ignores outputs, ledger record/promotion, malformed-ledger fail-closed, CLI exit codes |

These checks never touch `docs/SUBMISSIONS.md`, `assets/outputs/`, or Kaggle:
they copy the ledger into a temp dir and use CSV fixtures.
