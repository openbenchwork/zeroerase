.PHONY: gate test build

gate:
	uv run python experiments/run_pipelines.py
	uv run python experiments/run_controls.py
	uv run python experiments/run_repairs.py
	uv run python experiments/check_gate.py
	uv run python experiments/check_gate.py --check

test:
	uv run pytest -q

build:
	uv build
