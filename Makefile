.DEFAULT_GOAL := help
SHELL := /bin/zsh

UV := $(shell command -v uv 2>/dev/null || echo uv)
PY := $(UV) run python
KAGGLE := $(shell command -v kaggle 2>/dev/null || echo kaggle)
KAGGLE_TIMEOUT ?= 5000
NBS_KAGGLE := nbs
KERNEL_KAGGLE := ivannkamdem/name-that-llm

SUBDIR ?= tmp

SSH_TARGET      ?= baudroie.polytechnique.fr
PROJECT_ROOT    := $(abspath .)
REMOTE_REL      ?= $(patsubst $(HOME)/%,%,$(PROJECT_ROOT))
JUPYTER_PORT    ?= 8889
JUPYTER_TOKEN   ?= kpihx
SHARED_LAB_REL  ?= Labs/Explore/lab

.PHONY: help sync sync-cpu sync-xpu sync-cuda kernel smoke smoke-scripts check clean build push publish \
	kaggle-push kaggle-pull \
	rsync rkernel rtunnel tmp

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

rsync: ## Sync this project to $(SSH_TARGET):~/$(REMOTE_REL)/ (mirrors path from $$HOME)
	@echo "rsync -> $(SSH_TARGET):$(REMOTE_REL)/"
	@ssh "$(SSH_TARGET)" "mkdir -p '$(REMOTE_REL)'"
	@rsync -az --delete \
		--exclude .venv --exclude target --exclude node_modules --exclude __pycache__ \
		--exclude .ruff_cache --exclude .pytest_cache --exclude dist \
		./ "$(SSH_TARGET):$(REMOTE_REL)/"
	@echo "rsync done -> $(SSH_TARGET):$(REMOTE_REL)/"

rkernel: ## Start Jupyter Lab on $(SSH_TARGET) in $(REMOTE_REL)/$(SUBDIR) (venv shared with $(SHARED_LAB_REL); foreground; Ctrl+C stops)
	@echo "rkernel -> ssh -t $(SSH_TARGET)  (cd $(REMOTE_REL)$(if $(SUBDIR),/$(SUBDIR),), port $(JUPYTER_PORT))"
	@echo "venv -> .venv symlinked to ~/$(SHARED_LAB_REL)/.venv (single physical env, no duplicate CUDA wheels)"
	@echo "Tip: run 'make rtunnel' in another tmux pane, then connect VS Code Jupyter to http://127.0.0.1:$(JUPYTER_PORT)"
	@ssh -t "$(SSH_TARGET)" "export PATH=\"\$$HOME/bin:\$$HOME/.local/bin:\$$PATH\" && \
		VENV_LINK=\"\$$HOME/$(REMOTE_REL)/.venv\" && \
		VENV_REAL=\"\$$HOME/$(SHARED_LAB_REL)/.venv\" && \
		[ -x \"\$$VENV_REAL/bin/jupyter-lab\" ] || { echo \"ERROR: \$$VENV_REAL missing -- run 'make rkernel' in ~/$(SHARED_LAB_REL) first\"; exit 1; } && \
		( [ -L \"\$$VENV_LINK\" ] || rm -rf \"\$$VENV_LINK\" ) && \
		ln -sfn \"\$$VENV_REAL\" \"\$$VENV_LINK\" && \
		cd \"\$$HOME/$(REMOTE_REL)$(if $(SUBDIR),/$(SUBDIR),)\" && \
		\"\$$VENV_LINK/bin/jupyter-lab\" --no-browser --port=$(JUPYTER_PORT) \
			$(if $(JUPYTER_TOKEN),--IdentityProvider.token=$(JUPYTER_TOKEN),)"

rtunnel: ## LocalForward $(JUPYTER_PORT) -> $(SSH_TARGET) (attached/verbose; Ctrl+C stops; prefer a tmux pane)
	@echo "rtunnel -> ssh -N -v -L $(JUPYTER_PORT):localhost:$(JUPYTER_PORT) $(SSH_TARGET)"
	@echo "Attached (not detached). Prefer: tmux split + make rtunnel. Ctrl+C tears the tunnel down."
	@ssh -N -v -L "$(JUPYTER_PORT):localhost:$(JUPYTER_PORT)" "$(SSH_TARGET)"

sync: sync-xpu ## Default sync = Intel Arc XPU (local workstation)

sync-xpu:  ## Sync env Intel Arc XPU (torch 2.8.0+xpu, native, no IPEX)
	@$(UV) sync --extra xpu --python 3.12
	@echo "xpu env ready"

sync-cuda: ## Sync env NVIDIA CUDA cu130 (torch 2.8.0)
	@$(UV) sync --extra cuda --python 3.12
	@echo "cuda torch ready"

sync-cpu:  ## Sync env CPU-only torch
	@$(UV) sync --extra cpu --python 3.12
	@echo "cpu torch ready"

kernel: sync ## Register name-that-llm Jupyter kernel
	@$(PY) -m ipykernel install --user --name=name-that-llm --display-name="name-that-llm"
	@echo "kernel name-that-llm ready"

check:  ## Auto-format and lint code (imports sort, format, then check)
	@echo "Sorting imports with ruff..."
	@$(UV) run ruff check --select I --fix .
	@echo "Formatting code with ruff format..."
	@$(UV) run ruff format .
	@echo "Running final lint checks with ruff check..."
	@$(UV) run ruff check .
	@echo "make check passed cleanly"

build: check ## Remove dist/ if present and rebuild with uv
	@rm -rf dist
	@$(UV) build
	@echo "build complete in dist/"

push: check ## Push current branch to ALL remotes (auto-discovered via xargs)
	@git remote | xargs -r -I{} git push {} $(shell git branch --show-current)
	@echo "pushed to all remotes"

publish: build  ## Build then publish to PyPI (atomic)
	@$(UV) publish
	@echo "published"

kaggle-push:  ## Push + run Kaggle kernel nbs/kaggle (ivannkamdem/name-that-llm)
	@$(KAGGLE) kernels push -p $(NBS_KAGGLE) -t $(KAGGLE_TIMEOUT)
	@echo "kaggle kernel pushed"

kaggle-pull:  ## Pull Kaggle kernel source into nbs/kaggle
	@$(KAGGLE) kernels pull $(KERNEL_KAGGLE) -p $(NBS_KAGGLE) -m
	@echo "kaggle kernel pulled"

tmp:  ## Create a throwaway experiment script in tmp/ (usage: make tmp NAME=exp_name)
	@mkdir -p tmp
	@test -n "$(NAME)" || (echo "Usage: make tmp NAME=experiment_name"; exit 1)
	@printf '#!/usr/bin/env python3\n"""$(NAME) - throwaway experiment for name-that-llm"""\nfrom lab.kit import Context\n\nContext.display()\n\n# Experiment code here\nprint("Experiment $(NAME) ready")\n' > tmp/$(NAME).py
	@chmod +x tmp/$(NAME).py
	@echo "Created tmp/$(NAME).py -- run with: uv run tmp/$(NAME).py"

smoke: ## Quick smoke test: install env + run Context.display()
	@$(UV) sync --extra xpu
	@$(PY) -c "from lab.kit import Context; Context.display()"
	@echo "smoke test passed"

smoke-scripts: ## Lightweight stdlib checks for scripts/ (no network, no GPU)
	@./.venv/bin/python -m unittest discover -s tests -v
	@echo "smoke-scripts passed"