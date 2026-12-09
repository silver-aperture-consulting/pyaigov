# Contributing to pyaigov

Thank you for your interest in contributing! This guide covers everything you need to get started.

## Development setup

### 1. Clone the repository

```bash
git clone https://github.com/silver-aperture-consulting/pyaigov.git
cd pyaigov
```

### 2. Create a virtual environment

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 3. Install in editable mode with dev dependencies

```bash
pip install -e ".[dev]"
```

This installs `pyaigov` in editable mode plus the dev tools: `pytest`, `pytest-cov`, `ruff`, and `mypy`.

To also install all integration extras:

```bash
pip install -e ".[all,dev]"
```

---

## Running tests

```bash
# Run the full test suite
pytest

# With coverage report
pytest --cov=src/pyaigov --cov-report=term-missing

# Run a specific test file
pytest tests/test_safety_pii_scrubber.py -v

# Run tests matching a keyword
pytest -k "fairness" -v
```

---

## Linting and formatting

`pyaigov` uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting.

```bash
# Check for lint errors
ruff check src/ tests/ examples/

# Auto-fix fixable issues
ruff check --fix src/ tests/ examples/

# Format code
ruff format src/ tests/ examples/
```

---

## Type checking

```bash
mypy src/pyaigov
```

The project is configured with `strict = true` in `pyproject.toml`. All public APIs must be fully typed.

---

## Running examples

All core examples must run without error and without API keys:

```bash
python examples/quickstart.py
python examples/fairness_audit.py
python examples/prompt_safety.py
python examples/model_card_generator.py
python examples/nist_compliance_check.py
python examples/cost_tracking.py
python examples/evaluate_rag.py
```

---

## Project structure

```
pyaigov/
├── src/pyaigov/          # Package source
│   ├── safety/           # PII, injection, jailbreak, toxicity, guardrails
│   ├── fairness/         # Fairness metrics
│   ├── eval/             # Evaluation metrics and suites
│   ├── comply/           # Compliance frameworks and documentation
│   ├── observe/          # Observability tools
│   ├── validators/       # Composable input/output validation chains
│   ├── redteam/          # Automated adversarial red-teaming
│   ├── attribution/      # Source attribution and citation verification
│   └── integrations/     # Framework integrations
├── tests/                # pytest tests (mirrors src/ structure)
├── examples/             # Runnable example scripts
├── docs/                 # MkDocs documentation source
├── pyproject.toml        # Build config, dependencies, tool config
└── mkdocs.yml            # Documentation site config
```

---

## Pull request process

1. **Fork** the repository and create a feature branch from `main`:
   ```bash
   git checkout -b feat/my-feature
   ```

2. **Write tests** for any new behaviour. All PRs require tests.

3. **Ensure all checks pass** before opening a PR:
   ```bash
   pytest --cov=src/pyaigov
   ruff check src/ tests/ examples/
   mypy src/pyaigov
   ```

4. **Update documentation** — add or update the relevant page in `docs/` for any new public API.

5. **Open a pull request** against `main`. Use a clear title and describe:
   - What the PR adds or changes
   - Why the change is needed
   - How to test it

6. All PRs require at least one approving review before merge.

---

## Commit style

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(safety): add custom pattern support to PiiScrubber
fix(eval): handle empty EvalSuite without error
docs: update fairness guide with intersectional example
test(comply): add NistAiRmf coverage test
chore: bump numpy minimum to 1.26
```

---

## Adding a new integration

1. Create `src/pyaigov/integrations/<name>.py`
2. Add a lazy import guard — raise `IntegrationError` if the optional dep is missing
3. Add the extra to `[project.optional-dependencies]` in `pyproject.toml`
4. Write tests in `tests/test_integrations_<name>.py` using mocks
5. Add a section to `docs/integrations.md`

---

## Code of conduct

This project follows the [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). By participating, you agree to abide by its terms.

---

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
