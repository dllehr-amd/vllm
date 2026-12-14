# pr57079 validation (DROP THIS COMMIT BEFORE OPENING A PR)

Harness for checking the DeepSeek-V4 MXFP4 MoE backend change on gfx942.
The fix is the commit before this one, which revives
vllm-project/vllm#57079 by ekuznetsov139.

## The change
On ROCm, DSv4 auto-selection used to try only the AITER CK kernels and then
fall back to `TRITON_UNFUSED`. The CK kernels are gfx950-only, so gfx942
always ended up on `TRITON_UNFUSED`. Now, **on gfx942 only**, it tries
`AITER_TRITON_MXFP4_BF16` (`AiterW4A16ExpertsMonolithic`) before
`TRITON_UNFUSED`. Nothing else changes: not gfx950, not gfx1250, not other
models, not explicit `--moe-backend`.

## Run on an MI300X / MI325X
```bash
git fetch <fork> pr57079-dsv4-gfx942 && git checkout pr57079-dsv4-gfx942
MODEL=/path/to/DeepSeek-V4-Flash bash pr57079-validation/run_mi300.sh
# optional: GPTOSS=/path/to/gpt-oss-20b  ARMS="tp2ep_base tp2ep_patch"  GPU_UTIL=0.9
```
The script builds `vllm-57079:patched`: the nightly image with
`oracle.patch` applied to its installed vllm. It runs the selection unit
tests, then DSv4-Flash base vs patched at TP1 and at TP2+EP. Each arm
records the backend chosen at startup, GSM8K (1319 questions, 5-shot), and
c=1/c=16 throughput. Arms run one at a time. Output goes to
`./pr57079-results/summary.md`.

What to expect on gfx942: base arms log `TRITON_UNFUSED` and patched arms
log `AITER_TRITON_MXFP4_BF16`. GSM8K should match within about ±0.6%, and
decode should be faster; Eugene measured about 2× at c=1 on MI325.

Flash is about 149 GB of weights, so TP1 on a 192 GB MI300X is tight. If
TP1 runs out of memory, the TP2+EP arms are enough.

## Reference: MI350X (gfx950), 2026-12-14
Run before restricting the change to gfx942. On gfx950,
`VLLM_ROCM_USE_AITER_MOE=0` reproduces gfx942's backend choice, so B/C/G/H
are the gfx942-equivalent arms. The raw JSON is in `mi350x-reference/`.

| Arm | Backend | GSM8K | c=1 tok/s (TPOT ms) | c=16 tok/s (TPOT ms) |
|---|---|---|---|---|
| A base default | AITER_MXFP4_MXFP8 | 0.9500 | 106.1 (8.24) | 769.1 (16.26) |
| D patched default | AITER_MXFP4_MXFP8 | 0.9477 | 103.8 (8.29) | 759.4 (16.75) |
| B patched, AITER_MOE=0 | AITER_TRITON_MXFP4_BF16 | 0.9447 | 93.4 (9.61) | 699.0 (17.44) |
| C base, AITER_MOE=0 | TRITON_UNFUSED | 0.9500 | 75.6 (11.75) | 469.6 (25.31) |
| G patched, AITER_MOE=0, TP2+EP | AITER_TRITON_MXFP4_BF16 | 0.9500 | 90.6 (9.15) | 752.7 (14.44) |
| H base, AITER_MOE=0, TP2+EP | TRITON_UNFUSED | 0.9462 | 82.9 (11.10) | 509.5 (21.25) |
| I patched default, TP2+EP | AITER_MXFP4_MXFP8 | 0.9462 | 105.8 (8.26) | 832.5 (14.20) |
| gpt-oss-20b base / patched | AITER_MXFP4_BF16 | 0.318 / 0.331 | 370 / 368 | 3548 / 3527 |

The gpt-oss GSM8K is low on both arms because it runs through a completions
harness without the chat template. It is the same on both arms, so it is not
a regression.

Selection check over 888 combinations (arch × AITER env × parallel layout ×
routing × hash × explicit backend), with the gfx942 guard: 10 combinations
change, all DSv4 + gfx942 + auto, going from `TRITON_UNFUSED` to
`AITER_TRITON_MXFP4_BF16`. EPLB, mori all2all, and DP with hash routing
stay on `TRITON_UNFUSED`. Unit suites are identical base vs patched.
