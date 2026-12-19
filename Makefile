.PHONY: setup test lint reproduce

VENV := .venv
PYTHON := $(VENV)/bin/python
BEST_WEIGHTS := $(wildcard outputs/detector_yolo_v1/*/weights/best.pt)

setup:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv $(VENV); \
		uv pip install -e ".[dev]" --python $(PYTHON); \
	else \
		python3 -m venv $(VENV); \
		$(PYTHON) -m pip install --upgrade pip; \
		$(PYTHON) -m pip install -e ".[dev]"; \
	fi

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

# Reproduces every number in reports/MARLIN_report.md, fast path: assumes
# data/ is already populated (scripts/download_xview3_subset.md) and the
# detector is already trained (scripts/train_detector.py - hours, CPU-only,
# deliberately not run here). Fails fast if no trained weights exist yet,
# rather than silently skipping the steps that need them.
reproduce:
	@if [ -z "$(BEST_WEIGHTS)" ]; then \
		echo "error: no outputs/detector_yolo_v1/*/weights/best.pt found."; \
		echo "run 'python scripts/train_detector.py configs/detector_yolo.yaml' first (hours, CPU-only)."; \
		exit 1; \
	fi
	$(PYTHON) scripts/calibrate_fusion_weights.py configs/calibrate_fusion_weights.yaml
	$(PYTHON) scripts/run_ablations.py configs/run_ablations.yaml
	$(PYTHON) scripts/run_anomaly_eval.py configs/run_anomaly_eval.yaml
	# Uses whichever best.pt resolve_weights_path() finds by default; the
	# exact checkpoint path behind the report's own numbers is cited there.
	$(PYTHON) scripts/evaluate_detector.py configs/detector_yolo.yaml
	$(PYTHON) scripts/run_real_detection_ablations.py configs/run_real_detection_ablations.yaml
	$(VENV)/bin/marlin demo --out outputs/demo_dense_hard
