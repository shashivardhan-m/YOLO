# Contributing Guide

1. Create a feature branch from `main`.
2. Install dev dependencies (`pip install -r requirements-dev.txt`) and optional pre-commit hooks (`pre-commit install`).
3. Ensure all changes maintain:
   - Observational, simulation-only advisory semantics (no vehicle actuation commands).
   - Full type annotations (`mypy autonav scripts`).
   - PEP 8 / Ruff compliance (`ruff check autonav final.py scripts tests`).
   - Passing unit, regression, security, and integration tests (`pytest`).
4. Never commit `.env`, `.venv/`, `uploads/*.mp4`, caches, or unverified third-party checkpoints.
