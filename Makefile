PYTHON ?= python3

.PHONY: test typecheck run browser-check

test:
	$(PYTHON) -m pytest -q

typecheck:
	$(PYTHON) -m mypy --strict server scripts

# Offline by default: fake speech-to-text and the rule agent. See README.md for real providers.
run:
	$(PYTHON) -m uvicorn server.app:create_app --factory --host 127.0.0.1 --port 8000

# Needs Google Chrome. Starts and stops its own server.
browser-check:
	$(PYTHON) scripts/browser_check.py
