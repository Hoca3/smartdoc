# Makefile — shortcuts for common developer commands
# Usage: make <target>

.PHONY: install setup train api frontend test lint clean

# Install all dependencies into the current venv
install:
	pip install -r requirements.txt
	python -m spacy download en_core_web_sm

# First-time setup: create venv, install, download models
setup:
	python -m venv .venv
	@echo "Activate venv: source .venv/bin/activate (Linux/Mac) or .venv\\Scripts\\activate (Windows)"
	@echo "Then run: make install"

# Train the classifier on BBC News dataset
train:
	python scripts/train_classifier.py

# Start the FastAPI backend (auto-reload on file changes)
api:
	uvicorn api.main:app --reload --port 8000

# Start the Streamlit frontend
frontend:
	streamlit run frontend/app.py

# Run all tests
test:
	pytest tests/ -v --tb=short

# Run tests with coverage report
test-cov:
	pytest tests/ -v --cov=ml --cov=api --cov-report=term-missing

# Lint and format
lint:
	ruff check . && ruff format --check .

# Remove generated files
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache
