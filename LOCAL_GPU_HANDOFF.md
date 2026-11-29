# FlexGlue: local GPU handoff

Updated 29 November 2026. This guide and `tools/local_gpu/` bind the existing
correctness gates to their current fork review owners. The ownership refresh was
checked on CPU only. It clears no CUDA, quality or performance hold.

[Current local GPU queue](https://github.com/fringehush-gif/FlexGlue/pulls?q=is%3Apr+is%3Aopen+label%3Aneeds-local-gpu)

## Use the existing working environment

Use the previously working WSL CUDA/Triton environment and Linux filesystem.
Record the actual GPU, driver, Python, Torch, CUDA runtime and Triton versions.
This handoff requires no driver or package upgrade. Select an idle GPU explicitly
and record `CUDA_VISIBLE_DEVICES` if set. Do not run Python with `-O`.

```sh
nvidia-smi
python -c 'import sys, torch, triton; print(sys.version); print("Torch", torch.__version__, "CUDA", torch.version.cuda, "Triton", triton.__version__); print("CUDA available", torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

## Four families, nine owning heads

| Family | Fork PR and pinned head prefix | Owning gate |
| --- | --- | --- |
| Sampling | #19 `5f154fb31d06` | Native lattice tent/blur arithmetic, gradients and seeded actual-sampler output/RNG parity. |
| Sampling | #74 `0e1dd5c128ee` | Same helper and actual-sampler contracts with delayed address storage; child of #19. |
| Sampling | #75 `50414e98d751` | Delayed endpoint materialization, seeded full-output/RNG parity against the legacy KDE and full-materialization controls. Independent of #19/#74. |
| Readout | #22 `95f8a2c62107` | Native selected-root differentiation and recovered BF16 actual-head fixture; child of correctness owner #45. |
| Readout | #23 `90b86dc2a7b8` | FP16/BF16-to-FP32 policy and original FP16 CUDA failure regression; child of #22. |
| Readout | #24 `2cf92b6e4c0b` | Eligible Triton launch, rectangular exact-512 fixture and fallback/gradient/compiled delegation; child of #23. |
| Refinement | #25 `b0982301b43a` | Actual compiled selected-feature cache across pair generations; child of grid owner #57. |
| Refinement | #26 `3096a3aa292a` | Native/fused/fallback correlation, actual eight-block consumers and gradients; child of lifetime owner #58. |
| Covariance | #36 `1d98a6fb9f12` | Stored FP32 precision inversion, actual two-stage consumer and fullgraph-compiled forward; separate fork-main line. |

#26 no longer owns selected-feature extraction or its tests. Run #25 for that
gate. Keep the three readout results separate: promoted #24 cannot qualify
#22's native BF16 arithmetic. These are review families, not a combined runtime.

## Create clean target worktrees and run

The tooling checkout supplies the runner; each target supplies its own source
and maintained tests. Inspect existing work and choose a new empty run directory.
Do not reset, clean or overwrite another checkout. Replace these example paths:

```sh
set -e
flexglue_repo=/path/to/your/FlexGlue
flexglue_runs=/path/to/new/flexglue-local-20261129
git -C "$flexglue_repo" status --short
git -C "$flexglue_repo" worktree list
mkdir -p "$flexglue_runs/results"
git -C "$flexglue_repo" fetch --no-tags https://github.com/fringehush-gif/FlexGlue.git refs/heads/codex/local-gpu-handoff-20261121
git -C "$flexglue_repo" worktree add --detach "$flexglue_runs/tooling" FETCH_HEAD
flexglue_runner="$flexglue_runs/tooling/tools/local_gpu/qualify.py"
for flexglue_pr in 19 74 75 22 23 24 25 26 36; do
  git -C "$flexglue_repo" fetch --no-tags https://github.com/fringehush-gif/FlexGlue.git "pull/$flexglue_pr/head"
  git -C "$flexglue_repo" worktree add --detach "$flexglue_runs/pr$flexglue_pr" FETCH_HEAD
done
nvidia-smi > "$flexglue_runs/results/nvidia-smi.txt"
for flexglue_pr in 19 74 75 22 23 24 25 26 36; do
  python "$flexglue_runner" --pr "$flexglue_pr" \
    --repo "$flexglue_runs/pr$flexglue_pr" \
    --output "$flexglue_runs/results/pr$flexglue_pr.json" \
    > "$flexglue_runs/results/pr$flexglue_pr.log" 2>&1
done
```

The explicit fork URL avoids similarly numbered upstream PRs. `PROFILES` pins
full reviewed commits. If a live head changed, stop and inspect its source and
ownership before supplying a reviewed `--expected-head` replacement. Executable
changes must be committed and reviewed. For CUDA qualification, the runner checks
the real checkout root, clean executable source, import origins and source hashes.

CUDA is the default. Required tests must run with zero skips; compiled consumers
must actually compile, and required Triton paths must launch with interpreter
mode disabled. Read both JSON and logs. `--device cpu` runs a smoke only, including
an existing custom/compiled-forward test for #25; it cannot qualify CUDA caches,
kernels or labels. Share checks only after establishing source equivalence.

## Inputs, evidence and remaining holds

The runner uses generated inputs and model state, with no downloaded checkpoint
or scene. Its recovered BF16 fixture is retained byte-for-byte (1,839,042 bytes),
verified by SHA256 and loaded with `weights_only=True`. `fixtures/README.json`
records its provenance. The independent references and all numerical tolerances
remain unchanged.

Real-checkpoint quality, default-scatter variability and performance remain
separate gates. Measure a claimed benefit on the actual consumer with fixed
inputs/settings, synchronized warmed runs, interleaved A/B and A/A controls.
Distinguish active allocations, reserved memory, RSS and allocation volume.
Do not transfer historical measurements to a new combined tree. The #24 AMD
artifact proves offline gfx1100 compilation/linking only, not ROCm execution.

Return the tested head, clean-source identity, environment, command, executed and
skipped counts, complete numerical results and any measured claim with controls.
Keep existing GPU holds until their stated checks have evidence for the current
source or a demonstrated equivalent. A runner pass covers its bounded fixtures,
not every API, checkpoint-quality or performance decision. Keep this work on the
fork. The [original handoff](https://github.com/fringehush-gif/FlexGlue/blob/755bcf249026fb21ccfc8793c633395943da351d/LOCAL_GPU_HANDOFF.md)
retains the older campaign history and must not be treated as current ownership.
