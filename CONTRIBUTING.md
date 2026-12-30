# Contributing to tritcore

Thank you for your interest in contributing to **tritcore**!

## Development Setup

```bash
git clone https://github.com/JienWeng/tritcore.git
cd tritcore
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For CUDA/Triton/PTX kernel development on an NVIDIA GPU (`sm_80+`):

```bash
pip install -e ".[cuda,dev]"
```

## Code Quality & Testing

Before opening a pull request, please ensure all checks pass locally:

```bash
# Lint with ruff
ruff check src tests benchmarks

# Run the full test suite (CPU + CUDA/Triton/PTX when GPU is present)
pytest -v tests/
```

For changes to `src/tritcore/csrc/ternary_ptx_kernel.cu`, please also verify register pressure and zero spills with `nvcc -Xptxas -v` on your target architecture (`sm_80`, `sm_86`, `sm_89`, or `sm_90`).

## Pull Request Guidelines

- Keep PRs focused on a single feature, optimization, or bug fix.
- Include unit tests verifying exact `int32` accumulation parity for any kernel or bit-packing change.
- Update `CHANGELOG.md` under the unreleased or target release section for user-facing changes.
- Follow the Apache-2.0 license terms in `LICENSE`.
