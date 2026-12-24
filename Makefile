.PHONY: test lint eval-c1 eval-c3 eval-e2e schemas

schemas:
	.venv/bin/python -m contracts.export_schemas

lint:
	.venv/bin/ruff check .

test:
	.venv/bin/pytest -v

eval-c1:
	.venv/bin/python -m eval.run_child1_eval

eval-c3:
	.venv/bin/python -m eval.run_child3_eval

eval-e2e:
	.venv/bin/python -m eval.run_e2e --use-ollama

test-all: lint test eval-e2e
