## Summary
<!-- Briefly describe what this PR changes and why. -->

## Changes
-

## Verification
- [ ] `ruff check src tests benchmarks` passes
- [ ] `pytest -v tests/` passes (list CPU / CUDA device tested)
- [ ] If CUDA PTX kernels changed: `nvcc -Xptxas -v` audited (regs/thread, spills, SMEM)
- [ ] `CHANGELOG.md` updated if user-facing
