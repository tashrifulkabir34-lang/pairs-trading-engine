# Contributing

Thank you for your interest in contributing to the Pairs Trading / Statistical Arbitrage Engine.

---

## Getting Started

```bash
# 1. Fork and clone
git clone https://github.com/<your-username>/pairs-trading-engine.git
cd pairs-trading-engine

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install all dependencies (including dev tools)
pip install -r requirements.txt
pip install flake8 black isort

# 4. Run tests to confirm the baseline works
pytest tests/ -v
python tests/test_integration.py
```

---

## Project Layout

```
src/              Core strategy modules (one concern per file)
tests/            Unit tests + integration tests
notebooks/        Jupyter walkthroughs
docs/             Mathematical methodology
config/           YAML configuration
results/          Auto-generated output (gitignored)
```

---

## Making Changes

1. **Branch naming:** `feature/<short-description>` or `fix/<short-description>`
2. **One module per concern** — don't add backtrader imports to `metrics.py`, don't add signal logic to `cointegration.py`
3. **Write a test for every new function.** Tests in `tests/test_*.py`, integration tests in `tests/test_integration.py`
4. **No network calls in tests** — use synthetic data (see `make_synthetic_universe()` in `test_integration.py`)
5. **Docstrings required** for every public function: description, Parameters, Returns

---

## Code Style

- Line length: 100 chars max
- Formatter: `black` (run `black src/ tests/` before committing)
- Import order: `isort` (run `isort src/ tests/`)
- No bare `except:` — always catch specific exceptions

---

## Pull Request Checklist

- [ ] All existing tests pass (`pytest tests/ -v`)
- [ ] Integration tests pass (`python tests/test_integration.py`)
- [ ] New code has docstrings
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] No hardcoded file paths or API keys

---

## Reporting Issues

Please include:
- Python version (`python --version`)
- OS
- Full traceback
- Minimal reproducible example
