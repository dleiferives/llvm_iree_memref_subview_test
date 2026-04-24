# IREE Subview Benchmarks

This directory generates benchmarks to study `memref.subview` ops in IREE's
post-bufferization MLIR. The goal is to find real compiler-generated subview
patterns that match the partition-by-endpoint structure targeted by the alias
metadata propagation pass described in `progress-report.pdf`.

## What this does

Each benchmark is compiled through IREE's CPU codegen pipeline and the IR is
dumped immediately after `IREEComprehensiveBufferizePass` — the point where
`tensor` ops have been lowered to `memref` and tiling has produced
`memref.subview` ops inside `scf.for`/`scf.forall` loop nests.

## Setup

```bash
pip install onnx iree-base-compiler iree-base-runtime
```

## Build

```bash
make          # generate ONNX, import, compile, dump post-bufferize MLIR
make count    # print subview counts for all output files
make clean    # remove all generated files
```

Individual steps:

```bash
make onnx     # step 1: run gen_benchmarks.py -> *.onnx
make import   # step 2: iree-import-onnx -> *.mlirbc
make compile  # step 3: iree-compile -> *.vmfb  (runnable binaries)
make dump     # step 4: dump post-bufferize IR -> *_after_bufferize.mlir
```

## Benchmarks

| File | Description | Subviews |
|---|---|---|
| `matmul.mlir` | Hand-written 1024×1024 linalg.matmul | 2 |
| `polybench_2mm` | Polybench 2MM: D = α·A·B·C + β·E, all 1024×1024 | 6 |
| `batched_matmul` | Three chained batched matmuls [32,512,512] | 4 |
| `bert_block` | Transformer encoder block (seq=128, hidden=768, 12 heads) | 20 |
| `resnet_like` | ResNet-style CNN (4 stages, 3×3 convs, 64→512ch, 224×224) | 171 |

## Key finding

All subview pairs from these benchmarks have **identical offsets and sizes**
within the loop body — IREE's `CPUDoubleTilingExpert` creates two refs to the
same output tile (one to read the accumulator, one to write the result). This
means none of them match the **partition-by-endpoint** pattern
(`hi.offset = lo.offset + lo.size`) that `MarkAliasGroups` detects.

Adjacent tiles exist but appear at different loop iterations, so the pass never
sees two disjoint subviews of the same buffer simultaneously. This is the
"linalg tiling evaluation" deferred item from §7.3 of the progress report —
and the answer is: the pass does not fire on any of these compiler-generated
kernels.

## Files

```
matmul.mlir                   hand-written linalg matmul (source, not generated)
gen_benchmarks.py             generates all *.onnx models
Makefile                      orchestrates the full build
progress-report.pdf           alias metadata propagation pass design doc
*_after_bufferize.mlir        post-bufferize MLIR dumps (output, in git for reference)
```
