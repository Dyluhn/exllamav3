# EXL3 conversion checks

[Measurements](RESULTS.md) · [Commands and input data](RUNNING.md) · [Recorded runs](results)

These are conversion experiments against [ExLlamaV3 v1.7.4](https://github.com/turboderp-org/exllamav3/tree/813d9d3f13379770e260b9178a465fcb75ddf6fc). Each implementation branch has one commit on that base. This benchmark branch holds the scripts and data separately.

| Change | Scope | What to check |
|---|---|---|
| [Packed fractional history](https://github.com/Dyluhn/exllamav3/commit/119d7965d1286c5faaf906075cfb17c6b64e4d0c) | 1.5, 2.5 and 3.5 bpw MUL1 | [Peak allocation and scratch](RESULTS.md#allocation-during-one-projection) |
| [Fractional kernel](https://github.com/Dyluhn/exllamav3/commit/e51947f499150f9e13edd8e636b2f6c48b42fe99) | The same three rates on gfx1201 | [Fractional timings](RESULTS.md#fractional-on-gpu-0) |
| [Integer kernels](https://github.com/Dyluhn/exllamav3/commit/eac361121b90e7bf91884a7ec578448b838cf787) | 256-weight tiles at 1 through 8 bpw, all three codebooks, gfx1201 | [Integer timings](RESULTS.md#integer-on-gpu-0) |
| [Deterministic tail sampling](https://github.com/Dyluhn/exllamav3/commit/964eca7ecdaa8972de594e9077922e25c6e037fe) | Ties in tile mean square during scale fitting | [Repeatability and cost](RESULTS.md#scale-sampling) |
| [Generic integer scratch](https://github.com/Dyluhn/exllamav3/commit/4c5f4bfdd2afb7ea295312b475ceed54779c116b) | Limit generic integer scratch to the kernel's resident wave | [Allocation by dispatch and row length](RESULTS.md#generic-integer-scratch) |

## What the tests cover

* **Trellis decisions.** In the fractional search, let `u` be the incoming width and `v` the outgoing width. A destination `e` identifies the low `16 - v` bits of its winning window. Given winning branch `b`, the window is `(b << (16 - v)) | e` and the predecessor is `window >> u`. This lets the encoder store a compact branch ID. The on-disk bitstream stays the same. The [index check](layout.py) enumerates every window and the [independent CPU search](reference.py) also checks the winning paths.
* **GPU work.** Adjacent windows can share a predecessor, so a thread can use the same prior cost for several candidates. The gfx1201 paths cache decoded values, keep active costs in shared memory and avoid writing unused parts of the first traceback. The default architecture checks and both `EXL3_QT_OPTIMIZED` controls keep the original paths accessible. Integer rows of other lengths retain their original dispatch. The fractional speed patch alone retains the stock allocation.
* **Model output.** The [full MUL1 conversions](RESULTS.md#whole-models) use a fixed stock reader, the same calibration and the same evaluation tokens within each model. Check the file and tensor digests, the logit comparison and the next-token scores together. The timing includes conversion work beyond the search kernels. Separate [default-math comparisons](RESULTS.md#direct-command-line-conversions) exposed run-to-run variation with 3INST on both stock and the integer patch. The encoder patches target the cost of conversion at a fixed bitrate. They leave inference and the model's choice of bitrates alone.
* **Scale sampling.** A full ordering by energy and tile index resolves ties before taking the two tails. The sample and resulting scales can change where scores tie. This change is measured separately from the encoders.

## Reading the records

| Key | Contents |
|---|---|
| `vanilla` | Upstream base, also used for reading converted checkpoints |
| `guard` | Packed fractional history |
| `half` | gfx1201 fractional kernel |
| `whole` | gfx1201 integer kernels |
| `stable` | Stable scale sampler |
| `capacity` | Scratch limit for generic integer search |
| `fast` | All three encoder changes, stock sampler |
| `all` | Three encoder changes plus the sampler |
| `suite` | All five changes |
| `familyfinal` | Same tree as `all`, compiled with the upstream ROCm family targets |

Early GPU 0 runs labelled `history` and `speed` predate a CUDA-only launch bound. They correspond to `guard` and `fast`. Each pair has identical SHA-256 hashes for the tested HIP extension and Python quantizer. [Build records](results/builds.json) include the hashes, combined tree IDs, target lists and compiler resource measurements. [prepare.py](prepare.py) verifies all 325 merge orders for the 31 nonempty subsets.

The two test GPUs were AMD Radeon AI PRO R9700 cards. All performance and numerical results here are specific to the tested hardware and software. NVIDIA coverage is offline compilation only. The [selected test counts](results/tests.json) include skips and their reasons.

These changes and checks were developed with AI assistance. The benchmark scripts and per-run records are provided for independent review.
