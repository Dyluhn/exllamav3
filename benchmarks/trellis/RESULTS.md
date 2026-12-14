# Conversion and kernel results

Read each arrow as stock → candidate on the same GPU. A ratio above 1 means a speedup. See [build definitions](README.md) and [method and commands](RUNNING.md).

## Whole models

TinyLlama is the 1.1B intermediate checkpoint at 1,431k steps. All models use MUL1 with the default 6-bit head. The 3 / 4 recipe alternates the body layers. One perplexity is shown per row because the output files, tensor manifests, checked logits and next-token scores matched within the comparison. Scores are specific to the model and tokenizer.

Each link leads to the raw runs. Times and board energy are arithmetic means, peak is the largest PyTorch allocation peak, and n is the number of conversions per variant. Rows from the same file share their stock runs. The two boards have different power limits. Small changes near parity should be treated as timing noise.

Each variant ran twice in a mirrored sequence on the same board. CPU work or tests on the other GPU could overlap. The fractional speedup repeated across both cards. Integer results varied by model and included a slowdown on TinyLlama. See the ranges below for run-to-run variation.

| Model | GPU | Body bpw | Patch | n | Seconds | Speedup | Board Wh | Peak MiB | PPL |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0 | 3.5 | [Encoders](results/models/rdna35-g0.json) | 2 | 320.92 → 208.17 | 1.542× | 21.12 → 11.57 | 3587 → 3481 | 13.69459 |
| Qwen2.5-0.5B | 1 | 3.5 | [Encoders](results/models/rdna35-g1.json) | 2 | 333.92 → 211.27 | 1.581× | 20.34 → 11.01 | 3587 → 3481 | 13.69459 |
| Qwen2.5-0.5B | 0 | 3.5 | [Fractional](results/models/rdna35-g0.json) | 2 | 320.92 → 225.31 | 1.424× | 21.12 → 12.63 | 3587 → 3587 | 13.69459 |
| Qwen2.5-0.5B | 1 | 3.5 | [Fractional](results/models/rdna35-g1.json) | 2 | 333.92 → 222.69 | 1.500× | 20.34 → 11.91 | 3587 → 3587 | 13.69459 |
| Qwen2.5-0.5B | 0 | 4 | [Integer](results/models/rdna40-g0.json) | 2 | 226.34 → 209.49 | 1.080× | 12.99 → 11.34 | 3588 → 3483 | 13.43036 |
| Qwen2.5-0.5B | 1 | 4 | [Integer](results/models/rdna40-g1.json) | 2 | 231.33 → 217.90 | 1.062× | 12.38 → 10.90 | 3588 → 3483 | 13.43036 |
| TinyLlama | 1 | 3.5 | [Encoders](results/models/tiny35-g1.json) | 2 | 491.68 → 276.58 | 1.778× | 34.73 → 18.54 | 2616 → 2616 | 7.76561 |
| TinyLlama | 1 | 3.5 | [Fractional](results/models/tiny35-g1.json) | 2 | 491.68 → 278.95 | 1.763× | 34.73 → 18.90 | 2616 → 2616 | 7.76561 |
| TinyLlama | 1 | 4 | [Integer](results/models/tiny40-g1.json) | 2 | 291.48 → 299.44 | 0.973× | 19.68 → 18.37 | 2616 → 2616 | 7.67235 |

<details>
<summary>Other rates, additional checks and combined builds</summary>

| Model | GPU | Body bpw | Patch | n | Seconds | Speedup | Board Wh | Peak MiB | PPL |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0 | 1.5 | [Encoders](results/models/rdna15-g0.json) | 2 | 331.64 → 203.36 | 1.631× | 24.44 → 12.17 | 3587 → 3482 | 71.83821 |
| Qwen2.5-0.5B | 0 | 1.5 | [Fractional](results/models/rdna15-g0.json) | 2 | 331.64 → 213.59 | 1.553× | 24.44 → 13.16 | 3587 → 3587 | 71.83821 |
| Qwen2.5-0.5B | 0 | 1.5 | [Packed](results/models/rdna15-g0.json) | 2 | 331.64 → 313.90 | 1.056× | 24.44 → 22.71 | 3587 → 3587 | 71.83821 |
| Qwen2.5-0.5B | 0 | 2.5 | [Encoders](results/models/rdna25-g0.json) | 2 | 313.48 → 190.47 | 1.646× | 22.00 → 11.29 | 3588 → 3483 | 16.02930 |
| Qwen2.5-0.5B | 0 | 2.5 | [Fractional](results/models/rdna25-g0.json) | 2 | 313.48 → 203.52 | 1.540× | 22.00 → 12.31 | 3588 → 3588 | 16.02930 |
| Qwen2.5-0.5B | 0 | 2.5 | [Packed](results/models/rdna25-g0.json) | 2 | 313.48 → 307.51 | 1.019× | 22.00 → 21.01 | 3588 → 3588 | 16.02930 |
| Qwen2.5-0.5B | 0 | 3 | [Integer](results/models/rdna30-g0.json) | 2 | 220.75 → 181.88 | 1.214× | 14.22 → 10.95 | 3588 → 3482 | 14.34284 |
| Qwen2.5-0.5B | 1 | 3.5 | [Encoders](results/models/combined35-g1.json) (integration) | 2 | 304.25 → 189.69 | 1.604× | 19.87 → 10.68 | 3587 → 3481 | 13.69459 |
| Qwen2.5-0.5B | 1 | 3.5 | [Encoders + sampler](results/models/combined35-g1.json) (integration) | 2 | 304.25 → 188.80 | 1.611× | 19.87 → 10.66 | 3587 → 3481 | 13.69459 |
| Qwen2.5-0.5B | 1 | 3.5 | [Encoders + sampler, family build](results/models/combined35-g1.json) (integration) | 2 | 304.25 → 187.15 | 1.626× | 19.87 → 10.64 | 3587 → 3481 | 13.69459 |
| Qwen2.5-0.5B | 0 | 3.5 | [Packed](results/models/portable35-g0.json) | 2 | 306.50 → 308.57 | 0.993× | 20.88 → 20.28 | 3587 → 3587 | 13.69459 |
| Qwen2.5-0.5B | 1 | 3.5 | [Packed](results/models/portablefinal-g1.json) | 2 | 304.92 → 300.84 | 1.014× | 19.89 → 19.25 | 3587 → 3587 | 13.69459 |
| Qwen2.5-0.5B | 0 | 3.5 | [Sampler](results/models/portable35-g0.json) | 2 | 306.50 → 311.67 | 0.983× | 20.88 → 20.98 | 3587 → 3587 | 13.69459 |
| Qwen2.5-0.5B | 1 | 3.5 | [Sampler](results/models/portablefinal-g1.json) | 2 | 304.92 → 303.17 | 1.006× | 19.89 → 19.87 | 3587 → 3587 | 13.69459 |
| Qwen2.5-0.5B | 0 | 3 / 4 | [Integer](results/models/rdnamix-g0.json) | 2 | 229.13 → 200.68 | 1.142× | 13.67 → 11.20 | 3588 → 3482 | 13.86963 |
| Qwen2.5-0.5B | 1 | 3 / 4 | [Integer](results/models/rdnamix-g1.json) | 2 | 228.57 → 198.54 | 1.151× | 12.93 → 10.66 | 3588 → 3482 | 13.86963 |
| Qwen2.5-0.5B | 1 | 4 | [Encoders](results/models/combined40-g1.json) (integration) | 2 | 205.86 → 191.31 | 1.076× | 11.95 → 10.51 | 3588 → 3483 | 13.43036 |
| Qwen2.5-0.5B | 1 | 4 | [Encoders + sampler](results/models/combined40-g1.json) (integration) | 2 | 205.86 → 189.65 | 1.085× | 11.95 → 10.49 | 3588 → 3483 | 13.43036 |
| Qwen2.5-0.5B | 1 | 4 | [Encoders + sampler, family build](results/models/combined40-g1.json) (integration) | 2 | 205.86 → 188.77 | 1.091× | 11.95 → 10.47 | 3588 → 3483 | 13.43036 |
| Qwen2.5-0.5B | 0 | 5 | [Integer](results/models/rdna50-g0.json) | 2 | 217.41 → 189.15 | 1.149× | 13.60 → 10.96 | 3587 → 3481 | 13.18903 |
| Qwen2.5-0.5B | 1 | 6 | [All five](results/models/portable60-g1.json) | 2 | 263.52 → 226.39 | 1.164× | 16.44 → 13.15 | 3587 → 3481 | 13.12818 |
| Qwen2.5-0.5B | 1 | 6 | [Generic scratch](results/models/portable60-g1.json) | 2 | 263.52 → 262.74 | 1.003× | 16.44 → 16.46 | 3587 → 3490 | 13.12818 |
| Qwen2.5-0.5B | 0 | 6 | [Integer](results/models/rdna60-g0.json) | 2 | 252.51 → 207.36 | 1.218× | 17.11 → 13.48 | 3587 → 3481 | 13.12818 |
| TinyLlama | 1 | 3.5 | [Sampler](results/models/tinySampler-g1.json) | 2 | 499.34 → 500.15 | 0.998× | 34.82 → 34.84 | 2616 → 2616 | 7.76561 |

</details>

<details>
<summary>How much did conversion times vary between runs?</summary>

Both ranges show the shortest and longest observed times in seconds. The last column divides the fastest stock run by the slowest patched run. Above 1×, every patched run took less time than every stock run in the same experiment. These are observed ranges. Small samples cannot establish a bound for future runs.

| Model | GPU | Body bpw | Patch | Runs, stock / patch | Stock s | Patch s | Fastest stock / slowest patch |
|---|---:|---:|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0 | 1.5 | [Encoders](results/models/rdna15-g0.json) | 2 / 2 | 328.72–334.56 | 199.47–207.24 | 1.586× |
| Qwen2.5-0.5B | 0 | 1.5 | [Fractional](results/models/rdna15-g0.json) | 2 / 2 | 328.72–334.56 | 209.24–217.94 | 1.508× |
| Qwen2.5-0.5B | 0 | 1.5 | [Packed](results/models/rdna15-g0.json) | 2 / 2 | 328.72–334.56 | 312.24–315.57 | 1.042× |
| Qwen2.5-0.5B | 0 | 2.5 | [Encoders](results/models/rdna25-g0.json) | 2 / 2 | 308.49–318.47 | 188.85–192.08 | 1.606× |
| Qwen2.5-0.5B | 0 | 2.5 | [Fractional](results/models/rdna25-g0.json) | 2 / 2 | 308.49–318.47 | 201.93–205.11 | 1.504× |
| Qwen2.5-0.5B | 0 | 2.5 | [Packed](results/models/rdna25-g0.json) | 2 / 2 | 308.49–318.47 | 303.26–311.75 | 0.990× |
| Qwen2.5-0.5B | 0 | 3 | [Integer](results/models/rdna30-g0.json) | 2 / 2 | 218.11–223.39 | 181.75–182.01 | 1.198× |
| Qwen2.5-0.5B | 0 | 3.5 | [Encoders](results/models/rdna35-g0.json) | 2 / 2 | 317.00–324.83 | 207.29–209.05 | 1.516× |
| Qwen2.5-0.5B | 1 | 3.5 | [Encoders](results/models/combined35-g1.json) | 2 / 2 | 302.20–306.29 | 188.50–190.87 | 1.583× |
| Qwen2.5-0.5B | 1 | 3.5 | [Encoders](results/models/rdna35-g1.json) | 2 / 2 | 333.66–334.18 | 211.20–211.35 | 1.579× |
| Qwen2.5-0.5B | 1 | 3.5 | [Encoders + sampler](results/models/combined35-g1.json) | 2 / 2 | 302.20–306.29 | 187.49–190.10 | 1.590× |
| Qwen2.5-0.5B | 1 | 3.5 | [Encoders + sampler, family build](results/models/combined35-g1.json) | 2 / 2 | 302.20–306.29 | 186.67–187.63 | 1.611× |
| Qwen2.5-0.5B | 0 | 3.5 | [Fractional](results/models/rdna35-g0.json) | 2 / 2 | 317.00–324.83 | 219.81–230.81 | 1.373× |
| Qwen2.5-0.5B | 1 | 3.5 | [Fractional](results/models/rdna35-g1.json) | 2 / 2 | 333.66–334.18 | 222.32–223.05 | 1.496× |
| Qwen2.5-0.5B | 0 | 3.5 | [Packed](results/models/portable35-g0.json) | 2 / 2 | 304.66–308.33 | 303.27–313.87 | 0.971× |
| Qwen2.5-0.5B | 1 | 3.5 | [Packed](results/models/portablefinal-g1.json) | 2 / 2 | 304.74–305.10 | 300.72–300.97 | 1.013× |
| Qwen2.5-0.5B | 0 | 3.5 | [Sampler](results/models/portable35-g0.json) | 2 / 2 | 304.66–308.33 | 306.13–317.21 | 0.960× |
| Qwen2.5-0.5B | 1 | 3.5 | [Sampler](results/models/portablefinal-g1.json) | 2 / 2 | 304.74–305.10 | 302.79–303.55 | 1.004× |
| Qwen2.5-0.5B | 0 | 3 / 4 | [Integer](results/models/rdnamix-g0.json) | 2 / 2 | 224.26–234.00 | 200.26–201.10 | 1.115× |
| Qwen2.5-0.5B | 1 | 3 / 4 | [Integer](results/models/rdnamix-g1.json) | 2 / 2 | 224.42–232.72 | 191.19–205.90 | 1.090× |
| Qwen2.5-0.5B | 1 | 4 | [Encoders](results/models/combined40-g1.json) | 2 / 2 | 203.77–207.95 | 186.85–195.77 | 1.041× |
| Qwen2.5-0.5B | 1 | 4 | [Encoders + sampler](results/models/combined40-g1.json) | 2 / 2 | 203.77–207.95 | 189.10–190.19 | 1.071× |
| Qwen2.5-0.5B | 1 | 4 | [Encoders + sampler, family build](results/models/combined40-g1.json) | 2 / 2 | 203.77–207.95 | 186.93–190.62 | 1.069× |
| Qwen2.5-0.5B | 0 | 4 | [Integer](results/models/rdna40-g0.json) | 2 / 2 | 219.48–233.20 | 206.89–212.09 | 1.035× |
| Qwen2.5-0.5B | 1 | 4 | [Integer](results/models/rdna40-g1.json) | 2 / 2 | 229.00–233.65 | 211.70–224.09 | 1.022× |
| Qwen2.5-0.5B | 0 | 5 | [Integer](results/models/rdna50-g0.json) | 2 / 2 | 216.09–218.74 | 187.99–190.30 | 1.135× |
| Qwen2.5-0.5B | 1 | 6 | [All five](results/models/portable60-g1.json) | 2 / 2 | 262.68–264.36 | 224.82–227.96 | 1.152× |
| Qwen2.5-0.5B | 1 | 6 | [Generic scratch](results/models/portable60-g1.json) | 2 / 2 | 262.68–264.36 | 261.15–264.33 | 0.994× |
| Qwen2.5-0.5B | 0 | 6 | [Integer](results/models/rdna60-g0.json) | 2 / 2 | 251.54–253.48 | 206.78–207.95 | 1.210× |
| TinyLlama | 1 | 3.5 | [Encoders](results/models/tiny35-g1.json) | 2 / 2 | 470.81–512.56 | 274.37–278.80 | 1.689× |
| TinyLlama | 1 | 3.5 | [Fractional](results/models/tiny35-g1.json) | 2 / 2 | 470.81–512.56 | 275.36–282.54 | 1.666× |
| TinyLlama | 1 | 3.5 | [Sampler](results/models/tinySampler-g1.json) | 2 / 2 | 476.78–521.89 | 476.31–523.99 | 0.910× |
| TinyLlama | 1 | 4 | [Integer](results/models/tiny40-g1.json) | 2 / 2 | 290.49–292.48 | 273.95–324.94 | 0.894× |

</details>

## Direct command-line conversions

Separate Qwen2.5-0.5B runs use the converter's normal math defaults. Each sequence is stock, candidate, candidate, stock in four fresh processes. The first three checks compare files and tensor manifests. The final check compares logits and next-token scores using the stock reader. A difference between stock repeats means the setup itself varies.

| Device | Body bpw | Codebook | Build | Stock repeats | Candidate repeats | First A/B | Logits and scores |
|---|---:|---|---|---|---|---|---|
| [g0](results/direct/cli-g0-3.5-mul1-half.json) | 3.5 | mul1 | Fractional | same | same | same | same |
| [g1](results/direct/cli-g1-4-3inst-whole.json) | 4 | 3inst | Integer | differ | differ | differ | differ |
| [g1](results/direct/cli-g1-4-mcg-whole.json) | 4 | mcg | Integer | same | same | same | same |
| [g1](results/direct/cli-g1-4-mul1-whole.json) | 4 | mul1 | Integer | same | same | same | same |

A separate 4-bit Qwen comparison with 3INST varied under default math on GPU 1. Stock repeats differed in 2 of 629 tensors and patched repeats in 497. The first differences were in scales. All seven layer 0 trellises matched. With controlled math on GPU 0, all four checkpoints and the paired logits matched. On GPU 1 with default math I ran both encoder paths on the same inputs across 12,925 calls (2,962,926 tiles). All indices and reconstructed float bits matched, including a second call to the new path. The cause of the run-to-run variation remains unknown.

In order, default-math PPL was 13.405577, 13.417808, 13.389649, 13.405611. All 100 rows had at least one changed logit in each comparison to the first stock run. The stock repeats differed only in the two scale tensors on the output head. In the patched repeats the first differences were 11 scale tensors on layer 0. All seven packed trellises in that layer matched across all four runs. Trellises in later layers did differ. These runs cannot establish exact end-to-end agreement under default math.

[Default manifests](results/3inst/default) · [Controlled conversion](results/3inst/controlled.json) · [Paired calls](results/3inst/same-tiles.json) · [Reproduction](RUNNING.md#check-the-converter-with-its-default-blas-settings)

## Original weights and the effect of bitrate

These rows show how much each bitrate changes the source model. They use the same 100 WikiText sequences as the paired checkpoint comparisons. The stock checkpoint in each row matches the corresponding encoder output. PPL and top-1 agreement use 204,700 next-token positions. Mean KL uses the original model as the reference over all 204,800 positions, in nats.

| Model | Body bpw | Original PPL | EXL3 PPL | Mean KL | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| [Qwen2.5-0.5B](results/source/qwen-15.json) | 1.5 | 13.10352 | 71.83821 | 1.710985 | 42.56% |
| [Qwen2.5-0.5B](results/source/qwen-25.json) | 2.5 | 13.10352 | 16.02930 | 0.216454 | 77.00% |
| [Qwen2.5-0.5B](results/source/qwen-30.json) | 3 | 13.10352 | 14.34284 | 0.102890 | 83.73% |
| [Qwen2.5-0.5B](results/source/qwen-35.json) | 3.5 | 13.10352 | 13.69459 | 0.050610 | 88.00% |
| [Qwen2.5-0.5B](results/source/qwen-40.json) | 4 | 13.10352 | 13.43036 | 0.026632 | 91.26% |
| [Qwen2.5-0.5B](results/source/qwen-50.json) | 5 | 13.10352 | 13.18903 | 0.008366 | 94.88% |
| [Qwen2.5-0.5B](results/source/qwen-60.json) | 6 | 13.10352 | 13.12818 | 0.002239 | 97.15% |
| [TinyLlama](results/source/tiny-35.json) | 3.5 | 7.55726 | 7.76561 | 0.026297 | 92.26% |
| [TinyLlama](results/source/tiny-40.json) | 4 | 7.55726 | 7.67235 | 0.013524 | 94.32% |

Changing from 4 to 3.5 bits saves half a bit per body weight. The payload column counts the packed trellises only. Head, scale and embedding costs are unchanged. Each row compares rates on the same model and tokens. Lower NLL and PPL are better.

| Model | Payload saved at 3.5, MiB | PPL change | NLL change, nats/token | Sequences with lower loss at 4 bits |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 21.33 | +1.97% | +0.01948 | 98 / 100 |
| TinyLlama | 57.75 | +1.22% | +0.01208 | 95 / 100 |

## Distance from the source model

Upstream qbench scored a 10-row subset against each original model using the stock ExLlamaV3 backend. This second evaluation used 20,470 next-token targets and compared 20,480 distributions. The stock and candidate encoders matched on every per-position KL value at each rate. Perplexity here covers a smaller slice of WikiText-2 than the 100-row comparison above.

| Model | Body bpw | Stored layer bpw | PPL | Mean KL | Median KL | 90th percentile KL |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen2.5-0.5B](results/qbench/qwen-g0.json) | Source | 16.0000 | 12.14343 | — | — | — |
| [Qwen2.5-0.5B](results/qbench/qwen-g0.json) | 3.5 | 3.5246 | 12.64177 | 0.049322 | 0.028457 | 0.101775 |
| [Qwen2.5-0.5B](results/qbench/qwen-g0.json) | 4 | 4.0246 | 12.40753 | 0.025837 | 0.014513 | 0.052473 |
| [TinyLlama](results/qbench/tiny-g1.json) | Source | 16.0000 | 7.31681 | — | — | — |
| [TinyLlama](results/qbench/tiny-g1.json) | 3.5 | 3.5130 | 7.52170 | 0.027377 | 0.014084 | 0.058355 |
| [TinyLlama](results/qbench/tiny-g1.json) | 4 | 4.0130 | 7.44946 | 0.013856 | 0.006843 | 0.028300 |

## Allocation during one projection

Pythia layer 0, MLP up projection (512 × 2,048). Peak measures extra PyTorch allocation above the weight and Hessian. Released measures the drop after clearing the scratch cache. These numbers apply to a single matrix. Another stage such as the output head can still set the peak for a model.

| GPU | Patch | Body bpw | Peak MiB | Released MiB |
|---:|---|---:|---:|---:|
| [0](results/memory/g0) | Packed | 1.5 | 2097.86 → 177.86 | 2064.00 → 144.00 |
| [0](results/memory/g0) | Packed | 2.5 | 1065.86 → 169.86 | 1032.00 → 136.00 |
| [0](results/memory/g0) | Packed | 3.5 | 549.86 → 165.86 | 516.00 → 132.00 |
| [0](results/memory/g0) | Integer | 1 | 65.05 → 65.05 | 32.00 → 32.00 |
| [0](results/memory/g0) | Integer | 2 | 161.05 → 65.05 | 128.00 → 32.00 |
| [0](results/memory/g0) | Integer | 3 | 161.05 → 97.05 | 128.00 → 64.00 |
| [0](results/memory/g0) | Integer | 4 | 97.05 → 81.05 | 64.00 → 48.00 |
| [0](results/memory/g0) | Integer | 5 | 65.05 → 81.05 | 32.00 → 48.00 |
| [0](results/memory/g0) | Integer | 6 | 162.05 → 57.05 | 129.00 → 24.00 |
| [0](results/memory/g0) | Integer | 7 | 97.55 → 41.86 | 64.50 → 8.00 |
| [0](results/memory/g0) | Integer | 8 | 35.86 → 39.86 | 2.00 → 6.00 |
| [1](results/memory/g1) | Packed | 1.5 | 2097.86 → 177.86 | 2064.00 → 144.00 |
| [1](results/memory/g1) | Packed | 2.5 | 1065.86 → 169.86 | 1032.00 → 136.00 |
| [1](results/memory/g1) | Packed | 3.5 | 549.86 → 165.86 | 516.00 → 132.00 |
| [1](results/memory/g1) | Integer | 1 | 65.05 → 65.05 | 32.00 → 32.00 |
| [1](results/memory/g1) | Integer | 2 | 161.05 → 65.05 | 128.00 → 32.00 |
| [1](results/memory/g1) | Integer | 3 | 161.05 → 97.05 | 128.00 → 64.00 |
| [1](results/memory/g1) | Integer | 4 | 97.05 → 81.05 | 64.00 → 48.00 |
| [1](results/memory/g1) | Integer | 5 | 65.05 → 81.05 | 32.00 → 48.00 |
| [1](results/memory/g1) | Integer | 6 | 162.05 → 57.05 | 129.00 → 24.00 |
| [1](results/memory/g1) | Integer | 7 | 97.55 → 41.86 | 64.50 → 8.00 |
| [1](results/memory/g1) | Integer | 8 | 35.86 → 39.86 | 2.00 → 6.00 |
## Generic integer scratch

These are the two cached tensors for one configuration, excluding the model, inputs, outputs and allocator reserves. The table shows PyTorch allocated bytes in MiB. Each comparison used the unmodified dispatch rules or the explicit generic override. The two boards agreed on the dimensions and tensor sizes.

| Dispatch | bpw | Codebook | Row length | Rows, stock → patch | Allocation, MiB |
|---|---:|---|---:|---:|---:|
| Default | 6 | 3INST | 256 | 256 → 64 | 129.00 → 32.25 |
| Default | 6 | MCG | 256 | 256 → 64 | 129.00 → 32.25 |
| Default | 6 | MUL1 | 256 | 256 → 64 | 129.00 → 32.25 |
| Default | 6 | MUL1 | 258 | 256 → 64 | 131.00 → 32.50 |
| Default | 6 | MUL1 | 4096 | 256 → 64 | 2,049.00 → 512.25 |
| Default | 7 | MUL1 | 256 | 256 → 96 | 64.50 → 24.19 |
| Default | 7 | MUL1 | 258 | 256 → 96 | 65.00 → 24.38 |
| Default | 7 | MUL1 | 4096 | 256 → 96 | 1,024.50 → 384.19 |
| Forced generic | 1 | MUL1 | 256 | 256 → 128 | 4,128.00 → 2,064.00 |
| Forced generic | 1 | MUL1 | 512 | 256 → 128 | 8,224.00 → 4,112.00 |
| Forced generic | 2 | MUL1 | 256 | 256 → 128 | 2,064.00 → 1,032.00 |
| Forced generic | 3 | MUL1 | 256 | 256 → 32 | 1,032.00 → 129.00 |
| Forced generic | 4 | MUL1 | 256 | 256 → 96 | 516.00 → 193.50 |
| Forced generic | 5 | MUL1 | 256 | 256 → 96 | 258.00 → 96.75 |
| Forced generic | 6 | MUL1 | 256 | 256 → 64 | 129.00 → 32.25 |
| Forced generic | 7 | MUL1 | 256 | 256 → 96 | 64.50 → 24.19 |
| Forced generic | 8 | MUL1 | 256 | 256 → 256 | 32.25 → 32.25 |

Each of the [GPU 0](results/capacity/g0) and [GPU 1](results/capacity/g1) records also covers the optimized controls and the other forced configurations. The input, index and reconstruction hashes matched for every pair. The 256-value tile checks also compare the packed words. See [how to repeat this check](RUNNING.md#compare-integer-scratch).


## Tile and projection measurements

Scratch is the combined size of the cost and history tensors for the active configuration, expressed in MiB. Tile throughput and end-to-end conversion time measure different parts of the work. The projections use Pythia weights and synthetic calibration. Each directory also contains all ten measured batch sizes, including partial waves.

### Fractional on GPU 0

[Raw samples and hashes](results/bench/fractional-g0)

| Build | bpw and codebook | Scratch MiB | 128 tiles, ms | Speedup | Three projections, ms | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Packed | 1.5-mul1 | 2064 → 144 | 7.99 → 7.00 | 1.14× | 1762.39 → 1650.91 | 1.07× |
| Packed | 2.5-mul1 | 1032 → 136 | 6.28 → 5.91 | 1.06× | 1553.69 → 1496.74 | 1.04× |
| Packed | 3.5-mul1 | 516 → 132 | 5.97 → 5.78 | 1.03× | 1482.62 → 1443.57 | 1.03× |
| Fractional | 1.5-mul1 | 2064 → 2064 | 7.99 → 2.16 | 3.71× | 1762.39 → 444.82 | 3.96× |
| Fractional | 2.5-mul1 | 1032 → 1032 | 6.28 → 1.52 | 4.14× | 1553.69 → 332.96 | 4.67× |
| Fractional | 3.5-mul1 | 516 → 516 | 5.97 → 1.49 | 4.00× | 1482.62 → 330.52 | 4.49× |

Across the same configurations, the combined encoder build measured 3.74× to 4.14× for 128 tiles and 3.95× to 4.66× for the three projections.

### Fractional on GPU 1

[Raw samples and hashes](results/bench/fractional-g1)

| Build | bpw and codebook | Scratch MiB | 128 tiles, ms | Speedup | Three projections, ms | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Packed | 1.5-mul1 | 2064 → 144 | 8.20 → 7.42 | 1.11× | 1779.40 → 1667.31 | 1.07× |
| Packed | 2.5-mul1 | 1032 → 136 | 6.77 → 5.96 | 1.14× | 1566.66 → 1502.20 | 1.04× |
| Packed | 3.5-mul1 | 516 → 132 | 5.98 → 5.81 | 1.03× | 1491.36 → 1449.98 | 1.03× |
| Fractional | 1.5-mul1 | 2064 → 2064 | 8.20 → 2.12 | 3.88× | 1779.40 → 451.22 | 3.94× |
| Fractional | 2.5-mul1 | 1032 → 1032 | 6.77 → 1.48 | 4.58× | 1566.66 → 339.54 | 4.61× |
| Fractional | 3.5-mul1 | 516 → 516 | 5.98 → 1.45 | 4.13× | 1491.36 → 338.98 | 4.40× |

Across the same configurations, the combined encoder build measured 3.94× to 4.61× for 128 tiles and 3.91× to 4.54× for the three projections.

### Integer on GPU 0

[Raw samples and hashes](results/bench/integer-g0)

| Build | bpw and codebook | Scratch MiB | 128 tiles, ms | Speedup | Three projections, ms | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Integer | 1-3inst | 32 → 32 | 3.54 → 2.53 | 1.40× | 649.28 → 487.20 | 1.33× |
| Integer | 1-mcg | 32 → 32 | 3.57 → 2.53 | 1.41× | 648.17 → 477.74 | 1.36× |
| Integer | 1-mul1 | 32 → 32 | 3.55 → 2.51 | 1.42× | 647.59 → 480.00 | 1.35× |
| Integer | 2-3inst | 128 → 32 | 3.31 → 1.93 | 1.71× | 607.18 → 380.30 | 1.60× |
| Integer | 2-mcg | 128 → 32 | 3.31 → 1.91 | 1.73× | 607.21 → 381.89 | 1.59× |
| Integer | 2-mul1 | 128 → 32 | 3.31 → 1.91 | 1.74× | 606.66 → 380.98 | 1.59× |
| Integer | 3-3inst | 128 → 32 | 2.81 → 1.70 | 1.65× | 554.00 → 347.50 | 1.59× |
| Integer | 3-mcg | 128 → 32 | 2.82 → 1.70 | 1.67× | 551.66 → 345.98 | 1.59× |
| Integer | 3-mul1 | 128 → 64 | 2.82 → 1.43 | 1.96× | 549.45 → 319.79 | 1.72× |
| Integer | 4-3inst | 32 → 32 | 2.06 → 1.49 | 1.39× | 404.47 → 330.43 | 1.22× |
| Integer | 4-mcg | 32 → 32 | 2.06 → 1.48 | 1.39× | 402.95 → 330.51 | 1.22× |
| Integer | 4-mul1 | 64 → 48 | 1.74 → 1.50 | 1.16× | 368.39 → 317.71 | 1.16× |
| Integer | 5-3inst | 32 → 48 | 2.64 → 1.42 | 1.86× | 564.06 → 304.52 | 1.85× |
| Integer | 5-mcg | 32 → 48 | 2.64 → 1.42 | 1.85× | 563.04 → 306.20 | 1.84× |
| Integer | 5-mul1 | 32 → 48 | 2.63 → 1.42 | 1.85× | 566.33 → 306.66 | 1.85× |
| Integer | 6-3inst | 129 → 24 | 3.41 → 1.60 | 2.13× | 654.52 → 334.57 | 1.96× |
| Integer | 6-mcg | 129 → 24 | 3.31 → 1.60 | 2.07× | 656.05 → 333.48 | 1.97× |
| Integer | 6-mul1 | 129 → 24 | 3.29 → 1.59 | 2.07× | 660.47 → 332.52 | 1.99× |
| Integer | 7-3inst | 4 → 8 | 3.79 → 1.70 | 2.23× | 685.83 → 371.61 | 1.85× |
| Integer | 7-mcg | 8 → 8 | 4.81 → 1.71 | 2.81× | 945.64 → 371.85 | 2.54× |
| Integer | 7-mul1 | 64.5 → 8 | 4.99 → 1.69 | 2.95× | 912.29 → 369.72 | 2.47× |
| Integer | 8-3inst | 2 → 6 | 2.45 → 1.75 | 1.40× | 468.93 → 359.91 | 1.30× |
| Integer | 8-mcg | 2 → 6 | 2.43 → 1.75 | 1.39× | 470.57 → 360.56 | 1.31× |
| Integer | 8-mul1 | 2 → 6 | 2.46 → 1.75 | 1.41× | 465.98 → 359.92 | 1.29× |

Across the same configurations, the combined encoder build measured 1.14× to 2.93× for 128 tiles and 1.16× to 2.56× for the three projections.

### Integer on GPU 1

[Raw samples and hashes](results/bench/integer-g1)

| Build | bpw and codebook | Scratch MiB | 128 tiles, ms | Speedup | Three projections, ms | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Integer | 1-3inst | 32 → 32 | 3.52 → 2.49 | 1.41× | 653.80 → 483.36 | 1.35× |
| Integer | 1-mcg | 32 → 32 | 3.53 → 2.50 | 1.41× | 652.00 → 477.09 | 1.37× |
| Integer | 1-mul1 | 32 → 32 | 3.54 → 2.49 | 1.42× | 651.09 → 474.76 | 1.37× |
| Integer | 2-3inst | 128 → 32 | 3.26 → 1.90 | 1.72× | 612.64 → 381.67 | 1.61× |
| Integer | 2-mcg | 128 → 32 | 3.26 → 1.89 | 1.73× | 612.51 → 380.36 | 1.61× |
| Integer | 2-mul1 | 128 → 32 | 3.26 → 1.89 | 1.73× | 613.41 → 379.50 | 1.62× |
| Integer | 3-3inst | 128 → 32 | 2.77 → 1.67 | 1.66× | 556.07 → 345.96 | 1.61× |
| Integer | 3-mcg | 128 → 32 | 2.77 → 1.65 | 1.68× | 556.71 → 346.04 | 1.61× |
| Integer | 3-mul1 | 128 → 64 | 2.76 → 1.40 | 1.98× | 556.29 → 317.00 | 1.75× |
| Integer | 4-3inst | 32 → 32 | 2.04 → 1.46 | 1.40× | 404.50 → 332.01 | 1.22× |
| Integer | 4-mcg | 32 → 32 | 2.03 → 1.48 | 1.37× | 402.45 → 331.60 | 1.21× |
| Integer | 4-mul1 | 64 → 48 | 1.71 → 1.49 | 1.15× | 369.06 → 317.90 | 1.16× |
| Integer | 5-3inst | 32 → 48 | 2.60 → 1.41 | 1.84× | 557.60 → 305.51 | 1.83× |
| Integer | 5-mcg | 32 → 48 | 2.59 → 1.40 | 1.85× | 557.14 → 305.31 | 1.82× |
| Integer | 5-mul1 | 32 → 48 | 2.59 → 1.41 | 1.85× | 556.25 → 304.58 | 1.83× |
| Integer | 6-3inst | 129 → 24 | 3.37 → 1.56 | 2.15× | 657.77 → 330.76 | 1.99× |
| Integer | 6-mcg | 129 → 24 | 3.29 → 1.57 | 2.09× | 657.56 → 330.46 | 1.99× |
| Integer | 6-mul1 | 129 → 24 | 3.26 → 1.57 | 2.08× | 654.74 → 331.24 | 1.98× |
| Integer | 7-3inst | 4 → 8 | 3.74 → 1.69 | 2.22× | 679.89 → 370.30 | 1.84× |
| Integer | 7-mcg | 8 → 8 | 4.75 → 1.67 | 2.84× | 937.41 → 369.93 | 2.53× |
| Integer | 7-mul1 | 64.5 → 8 | 4.98 → 1.68 | 2.97× | 904.45 → 369.49 | 2.45× |
| Integer | 8-3inst | 2 → 6 | 2.46 → 1.73 | 1.42× | 467.07 → 361.30 | 1.29× |
| Integer | 8-mcg | 2 → 6 | 2.45 → 1.73 | 1.42× | 464.74 → 360.28 | 1.29× |
| Integer | 8-mul1 | 2 → 6 | 2.42 → 1.72 | 1.41× | 463.47 → 359.70 | 1.29× |

Across the same configurations, the combined encoder build measured 1.15× to 2.98× for 128 tiles and 1.16× to 2.53× for the three projections.

### Batch sizes and the 8-bit cutoff

Each entry spans all codebooks and rates for the listed branch. The 8-bit rows isolate the dispatch threshold. On these boards 32 tiles fit one block per reported multiprocessor. At 8 bits the first three batch sizes keep the original kernel. Small differences around 1× include timing noise.

| GPU | Patch | 1 | 17 | 32 | 33 | 64 | 96 | 128 | 131 | 256 | 513 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Packed | 0.99–1.00 | 1.00–1.02 | 1.00–1.02 | 1.00–1.02 | 1.00–1.14 | 1.02–1.15 | 1.03–1.14 | 1.02–1.08 | 1.04–1.09 | 1.04–1.09 |
| 0 | Fractional | 6.47–9.77 | 6.49–9.71 | 6.11–8.99 | 4.36–5.90 | 4.78–5.94 | 3.92–4.54 | 3.71–4.14 | 4.24–5.29 | 3.83–4.48 | 4.05–4.78 |
| 1 | Packed | 0.99–1.01 | 1.00–1.02 | 1.00–1.03 | 1.00–1.03 | 1.00–1.15 | 1.02–1.21 | 1.03–1.14 | 1.02–1.09 | 1.08–1.09 | 1.05–1.09 |
| 1 | Fractional | 6.50–9.77 | 6.36–9.62 | 6.15–9.04 | 4.43–5.92 | 4.88–6.09 | 4.29–4.61 | 3.88–4.58 | 4.43–5.44 | 3.94–4.70 | 4.14–4.95 |
| 0 | Integer 1–7 | 1.04–3.36 | 1.06–3.40 | 1.09–3.27 | 1.16–2.83 | 1.17–2.89 | 1.25–2.92 | 1.16–2.95 | 1.27–2.83 | 1.24–2.80 | 1.26–2.79 |
| 0 | Integer 8 | 1.00–1.00 | 0.99–1.02 | 0.99–1.00 | 1.48–1.49 | 1.46–1.48 | 1.62–1.66 | 1.39–1.41 | 1.50–1.53 | 1.55–1.57 | 1.54–1.56 |
| 1 | Integer 1–7 | 1.04–3.36 | 1.08–3.35 | 1.09–3.20 | 1.16–2.81 | 1.18–2.88 | 1.24–2.91 | 1.15–2.97 | 1.28–2.79 | 1.25–2.81 | 1.26–2.78 |
| 1 | Integer 8 | 1.00–1.00 | 1.00–1.01 | 0.99–1.01 | 1.45–1.48 | 1.48–1.49 | 1.62–1.65 | 1.41–1.42 | 1.53–1.55 | 1.55–1.57 | 1.55–1.56 |

## Scale sampling

The sampler comparison tests repeatability. The chosen sample can change for equal mean squares. These counts use the same input and 64 calls per score pattern.

| GPU | Distinct scores | Unique ordered samples | Distinct fitted scales |
|---:|---:|---:|---:|
| [0](results/scale/g0) | 4096 | 1 → 1 | 1 → 1 |
| [0](results/scale/g0) | 7 | 50 → 1 | 25 → 1 |
| [0](results/scale/g0) | 1 | 12 → 1 | 9 → 1 |
| [1](results/scale/g1) | 4096 | 1 → 1 | 1 → 1 |
| [1](results/scale/g1) | 7 | 43 → 1 | 21 → 1 |
| [1](results/scale/g1) | 1 | 12 → 1 | 8 → 1 |

The same sparse 2,048 × 512 matrix went through scale fitting, LDLQ, refitting and packing 16 times. Each value below counts distinct outputs. The final column gives the proxy error range on stock and the single value on the sampler patch.

| GPU | Global scales | Reconstructed weights | Packed trellises | Proxy error |
|---:|---:|---:|---:|---|
| [0](results/scale/g0) | 11 → 1 | 9 → 1 | 2 → 1 | 0.008822030–0.008822321 → 0.008822320 |
| [1](results/scale/g1) | 10 → 1 | 9 → 1 | 2 → 1 | 0.008822030–0.008822321 → 0.008822320 |

An untimed 3.5-bit conversion checked both tails of each real sample against a stable order. The stock sampler ran with the stock encoder on GPU 0 and the combined encoders on GPU 1. A tie inside a tail can reorder the sample even if the selected set stays the same. Variation counts calls with more than one tail sequence in eight attempts.

| Model | GPU | Calls | With ties | At cutoff | Order or set changed | Variation |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen](results/scale_audit/observe-qwen-g0.json) | 0 | 169 | 1 | 0 | 1 | 0 |
| [Qwen](results/scale_audit/observe-qwen-g1.json) | 1 | 169 | 1 | 0 | 1 | 0 |
| [TinyLlama](results/scale_audit/observe-tiny-g0.json) | 0 | 155 | 2 | 0 | 1 | 0 |
| [TinyLlama](results/scale_audit/observe-tiny-g1.json) | 1 | 155 | 2 | 0 | 1 | 0 |

The cost measurements time just the scale sampler on seeded random matrices, including a large vocabulary projection. The peak allocation above the input was the same for both versions in every row.

| GPU | Shape | Time in ms | Extra allocation, MiB |
|---:|---|---:|---:|
| 0 | 512x512 | 0.1180 → 0.1037 | 1.01 |
| 0 | 512x2048 | 0.1329 → 0.1171 | 4.03 |
| 0 | 896x151936 | 3.4218 → 3.4894 | 522.90 |
| 0 | 2048x2048 | 0.2003 → 0.1587 | 16.07 |
| 0 | 4096x16384 | 1.9121 → 1.6921 | 257.09 |
| 1 | 512x512 | 0.1190 → 0.1123 | 1.01 |
| 1 | 512x2048 | 0.1356 → 0.1198 | 4.03 |
| 1 | 896x151936 | 3.4799 → 3.6286 | 522.90 |
| 1 | 2048x2048 | 0.2126 → 0.1671 | 16.07 |
| 1 | 4096x16384 | 2.0200 → 1.7822 | 257.09 |

## Tests and packaging

Each run covers the quantization kernels, conversion tests and embedding table tests with slow cases enabled. The test totals differ because each topic adds targeted cases. [The test records](results/tests.json) also include CPU checks, override runs and skip reasons. CUDA-only tests require NVIDIA hardware.

| Build | GPU | Passed | Skipped |
|---|---:|---:|---:|
| Stock | 0 | 724 | 198 |
| Packed | 1 | 727 | 198 |
| Fractional | 0 | 727 | 198 |
| Integer | 0 | 749 | 197 |
| Sampler | 1 | 748 | 198 |
| Generic scratch | 1 | 729 | 198 |
| Encoders | 1 | 755 | 197 |
| Encoders + sampler | 0 | 779 | 197 |
| All five | 0 | 784 | 197 |
| Encoders + sampler, family build | 0 | 779 | 197 |

The [nine clean JIT exports](results/wheels/rebuilds.json) matched the CPU search on all 27 kernel configurations. On PyTorch 2.11, both the native wheel and the JIT wheel of the three encoders plus sampler matched for all 27 cases.

The separate [PyTorch 2.13 ROCm wheel check](RUNNING.md#test-the-pytorch-213-rocm-wheels) used the four architecture families in the upstream build. Both extracted wheels were tested on gfx1201. They matched the CPU search and each other on 521 tiles per configuration and three Pythia projections. These runs check compatibility. All performance tables use PyTorch 2.11.

| PyTorch 2.13 build | Wheel, MiB | Extension, MiB | Passed | Skipped |
|---|---:|---:|---:|---:|
| [Stock](results/wheels/rocm213-vanilla.json) | 92.09 | 202.74 | 724 | 198 |
| [Encoders + sampler](results/wheels/rocm213-all.json) | 92.54 | 203.21 | 779 | 197 |
