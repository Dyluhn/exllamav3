# Reproducing the EXL3 comparisons

The implementation commits stand on their own. This directory lives on a separate branch of the fork and contains the comparison tools and measurements. All paths below start in `benchmarks/trellis` on that branch. Use a normal clone that includes the five topic branches. A shallow clone of the benchmark branch alone lacks the commits needed for the merge checks.

## Check the records without a GPU

Run with Python 3.12 and leave assertions enabled. The first two checks use only the standard library and Git. The third uses NumPy.

```bash
python report.py
python prepare.py
python layout.py
```

* [report.py](report.py) checks the recorded hashes, build identities, timings and model scores. Add `--verbose` to print every comparison. This checks the consistency of the records. Repeating the GPU work requires the inputs below.
* [prepare.py](prepare.py) checks the parent of each topic, attempts every order of every nonempty subset with Git, and compares each resulting tree with [the recorded trees](results/builds.json). Synthetic merge objects live in a temporary object directory. Use Git with `merge-tree --write-tree` support.
* [layout.py](layout.py) enumerates 16-bit windows, checks the packed history addressing, and checks that adjacent outputs grouped for a shared cost really have the same predecessor. This is a CPU check of the indexing rules.

## Set up one GPU

Use a clean environment with the dependencies from the source tree, PyTorch for the target GPU, the matching compiler, Ninja and pytest. The WikiText step also needs PyArrow. An installed binary `exllamav3_ext` could hide the implementation being measured, so [run.sh](run.sh) checks for that and builds each extension in a separate directory before invoking the requested tool. Run these commands in Bash and keep the absolute paths. The helper changes the working directory to each source tree.

```bash
work=$(mktemp -d)
export HIP_VISIBLE_DEVICES=0
export MAX_JOBS=3
python prepare.py --export "$work/src"
python inputs.py "$work/data" pythia
src="$work/src"
pythia="$work/data/pythia/model.safetensors"
```

Select the device with `CUDA_VISIBLE_DEVICES` on CUDA. The two gfx1201 specializations run only on matching hardware. Use `--builds vanilla guard` with `prepare.py` to export only those two trees, for example. None of the GPU runs needs to install the fork over an existing environment.

The [input manifest](inputs.json) pins public model and dataset revisions and each input file's SHA-256. The input helper downloads only the named sources and checks every file. Add `--check-only` for files already present. The tools never write to a model directory. Use a fresh output path for each call.

## Check tile results and time real projections

For a check that does not take the stock GPU search as ground truth, [reference.py](reference.py) solves both trellis sweeps in NumPy. It uses the independent codebook and bitstream routines in the upstream tests, enumerates all 65,536 windows at each step and stores a complete winning window for every destination. It rounds the residual to FP16 and rounds again after squaring and adding the previous cost. The CPU result covers five finite tiles per configuration, including ties and a near-zero tile. The GPU comparison checks SHA-256 digests of the windows, floating-point reconstructions and packed streams. The CPU command needs NumPy and PyTorch, with no extension build.

```bash
PYTHONPATH="$src/vanilla/tests" python reference.py "$work/reference.json"
for tag in vanilla guard half whole stable capacity fast all suite; do
    ./run.sh "$src/$tag" reference.py "$work/ref-$tag.json" --baseline "$work/reference.json"
done
```

For broader comparisons against stock and timing data, run the following.

```bash
./run.sh "$src/vanilla" bench.py fractional "$work/baseline.json" --pythia "$pythia"
for tag in guard half fast; do
    ./run.sh "$src/$tag" bench.py fractional "$work/$tag.json" \
        --pythia "$pythia" --baseline "$work/baseline.json"
done

./run.sh "$src/vanilla" bench.py integer "$work/int-base.json" --pythia "$pythia"
./run.sh "$src/whole" bench.py integer "$work/int-new.json" \
    --pythia "$pythia" --baseline "$work/int-base.json"

./run.sh "$src/vanilla" memory.py "$pythia" "$work/mem-base.json"
./run.sh "$src/guard" memory.py "$pythia" "$work/mem-new.json" --baseline "$work/mem-base.json"

./run.sh "$src/all" pytest -q --slow --devices 0 tests/kernels/quant \
    tests/conversion tests/modules/embedding/test_embedding_table.py
```

Omit `--pythia` for a tile-only smoke test. For the recorded timed runs, each group was run again in reverse order in fresh processes. Each batch size has five synchronized samples after warmup. Each matrix has three. The summaries take the median within each process, then the arithmetic mean across both directions. The projection total sums the three means. Ratios divide stock time by candidate time.

The finite set has 4,099 tiles per configuration, including zeros, rounded values, repeated halves, small values and exactly representable streams. An independent reference in upstream's `tests/testlib/trellis.py` checks overlap around the ring, decoding, packing and unpacking. The 81 stress inputs per configuration include infinities, NaNs and overflow. For these, the check is agreement with stock. The three real matrices are layer 0 QKV, MLP up and MLP down from Pythia-70M. Their calibration covariance uses seeded, correlated synthetic inputs. The reported checks include the packed fields, reconstructed weights, proxy error and CPU reader output. Only the comparison of the CPU decoder with the GPU reconstruction uses a tolerance. All cross-build comparisons use equality.

[Memory measurements](memory.py) warm up the 512 × 2,048 MLP projection, release cached scratch, and measure the extra peak PyTorch allocation above the resident weight and calibration matrix during one more quantization. The released bytes are the drop when clearing the quantizer's cache after dropping outputs. Allocator reservation and process-wide VRAM are separate quantities.

## Exercise rare inputs and multiple GPUs

```bash
./run.sh "$src/vanilla" half_patterns.py fractional "$work/patterns-stock.json"
./run.sh "$src/half" half_patterns.py fractional "$work/patterns-half.json" \
    --baseline "$work/patterns-stock.json"

HIP_VISIBLE_DEVICES=0,1 ./run.sh "$src/vanilla" split.py "$work/split-stock.json"
HIP_VISIBLE_DEVICES=0,1 ./run.sh "$src/fast" split.py "$work/split-fast.json" \
    --baseline "$work/split-stock.json"
```

Use `integer` and `whole` for the other group. [half_patterns.py](half_patterns.py) promotes all 65,536 binary16 bit patterns to float32. It checks constant tiles and injection at positions 0, 127, 128 and 255 in otherwise random tiles. This covers the two pass boundaries. It does not exhaust all possible tiles. [split.py](split.py) compares multi-device output to a single-device call with each GPU as primary, including uneven splits, non-default streams and partial waves.

## Compare integer scratch

Run each dispatch in a fresh process to keep the memoized buffers separate. The first pair uses the device defaults. The second forces the generic kernel at every bitrate. Allow at least 9 GiB free on the test GPU for the largest stock buffer.

```bash
./run.sh "$src/vanilla" capacity.py "$work/default-stock.json"
./run.sh "$src/capacity" capacity.py "$work/default-new.json" --baseline "$work/default-stock.json"
./run.sh "$src/vanilla" capacity.py "$work/generic-stock.json" --generic
./run.sh "$src/capacity" capacity.py "$work/generic-new.json" --generic --baseline "$work/generic-stock.json"
```

[capacity.py](capacity.py) records the extension's occupancy query, buffer dimensions, tensor bytes and the change in PyTorch allocated bytes after clearing the cache. Each batch exceeds one resident wave. The checks verify the overlap around each ring, decode the indices independently, re-encode the last three rows on their own and compare all outputs with stock. Longer MUL1 rows use the row encoder without the 256-value tile packer. On a different GPU, occupancy and the choice of kernel can both change.

## Check the scale sampler

```bash
./run.sh "$src/vanilla" scale_ties.py "$work/ties-base.json"
./run.sh "$src/stable" scale_ties.py "$work/ties-new.json" --require-stable
./run.sh "$src/vanilla" scale_layer.py "$work/layer-base.json"
./run.sh "$src/stable" scale_layer.py "$work/layer-new.json" --require-stable
./run.sh "$src/vanilla" scale_cost.py "$work/cost-base.json"
./run.sh "$src/stable" scale_cost.py "$work/cost-new.json"
```

The tied examples exercise both the sample order and the fitted global scale. The separate sparse matrix exercises LDLQ and packing. Tied scores can intentionally produce different samples from stock. These tests check repeatability within the new implementation. Different hardware can produce different tie patterns.

To observe tied tail scores in a real conversion, use the input helper below, then run `./run.sh "$src/vanilla" scale_audit.py "$work/data/qwen" "$work/observed"`. This records whether each tie changed the ordered sample against a stable sort, whether it straddled the cutoff, and how many distinct tails appeared across eight calls. The first sample goes to the real converter. Omit these instrumented runs from timing comparisons.

## Convert and compare checkpoints

```bash
python inputs.py "$work/data" qwen wiki
python wiki.py "$work/data/wiki/wikitext-2-raw-v1/test-00000-of-00001.parquet" "$work/wiki.txt"
for tag in vanilla half; do
    ./run.sh "$src/$tag" convert_model.py "$work/data/qwen" "$work/run-$tag" --bits 3.5
done
./run.sh "$src/vanilla" quality.py "$work/run-vanilla/output" "$work/run-half/output" \
    "$work/wiki.txt" "$work/quality.json"
```

For integer tests use `whole` and `--bits 4`. To compare the mixed Qwen2.5 allocation, add `--recipe "$PWD/alternating.yaml"` to both calls at 3.5. To change models, pass the appropriate key to `inputs.py` and replace the input directory in both conversions.

| Key | Source | Directory | Source weights |
|---|---|---|---:|
| `qwen` | Qwen2.5-0.5B | `"$work/data/qwen"` | 0.9 GiB |
| `tiny` | TinyLlama-1.1B intermediate | `"$work/data/tiny"` | 4.1 GiB |

Use a fresh directory for each conversion. Keep room for both output checkpoints and intermediate files.

[scale_audit.py](scale_audit.py) can replace the conversion wrapper in a separate untimed diagnostic run to count ties in the sampled tails.

[convert_model.py](convert_model.py) invokes the checkout's `convert.py` with the bundled calibration data, 250 rows of 2,048 tokens, MUL1 and a 3,600-second checkpoint interval. The timer includes calibration, quantization and file writing. It excludes JIT compilation, fingerprinting and evaluation. For each comparison the reported wall times are arithmetic means over the mirrored order stored in the result. Each record has a hash per output file and one hash of a canonical manifest of all tensor names, dtypes, shapes and raw byte hashes. The requested bitrate describes the body. The output head uses the default 6 bits. See `rates` for counts of encoded weights.

[quality.py](quality.py) loads the two checkpoints side by side in the **unmodified** reader. It follows the non-overlapping evaluation in upstream's `eval/ppl.py`, using the first 100 sequences of 2,048 tokens in WikiText-2 raw test. It compares actual-vocabulary logits as bytes, hashes the target log probabilities and checks NLL and perplexity for 204,700 next-token predictions. Identical repeat files need only one evaluation per build. Different bitrates are separate experiments.

For optional power sampling, export `AMDGPU_POWER` with the path to the correct physical board's `hwmon/power1_average` file before conversion. Match the PCI address to the GPU, especially with remapped device indices. The wrapper integrates the readings using trapezoids at roughly 250 ms intervals. The [per-run traces](results/power) store pairs of elapsed seconds and watts. The first and last timestamps bracket the timer and are clipped to its endpoints for integration. This is an estimate of board energy during conversion. Host power, electricity pricing and whole-system energy are outside this measurement.

## Measure the effect of bitrate

Compare the unquantized source with the stock conversion at each body rate. This uses the source model and one checkpoint at a time on the same GPU. The 100 rows, attention mode and next-token scoring match the paired comparison above. Mean KL is computed over the full sequence using the upstream `compute_kl_div` helper with the source as the target distribution. Top-1 agreement counts positions where both models choose the same highest-scoring token. It does not measure accuracy against ground truth.

```bash
./run.sh "$src/vanilla" source_quality.py qwen "$work/data/qwen" \
    "$work/run-vanilla/output" "$work/run-vanilla/result.json" \
    "$work/wiki.txt" "$work/source-35.json"
```

Pass the appropriate key and path for the other models. The [source records](results/source) include the board number and requested bitrate. For Qwen2.5 at 3.5 and 4 bpw, the scoring input was regenerated with the combined encoders and the integer encoder respectively. The file digests and full tensor manifests had to match the earlier stock conversion before scoring with the stock reader. [report.py](report.py) checks the checkpoint files, target log probability digest and scores against the whole-model comparisons.

## Compare with the original model in qbench

Use the upstream evaluation dependencies for `eval/qbench.py`, including datasets, matplotlib, pandas and seaborn. Make four checkpoints as above, with the stock and fractional builds at 3.5 bits and the stock and integer builds at 4 bits. The following example assumes the 4-bit runs are named `run-vanilla4` and `run-whole4`.

```bash
./run.sh "$src/vanilla" qbench_check.py "$work/qbench" "$work/wiki.txt" "$work/data/qwen" \
    "$work/run-vanilla/output" "$work/run-half/output" \
    "$work/run-vanilla4/output" "$work/run-whole4/output"
```

[qbench_check.py](qbench_check.py) writes a local project and feeds the first ten rows from the same WikiText evaluation to the upstream trace interface. The first token of each row is the context. The unmodified ExLlamaV3 backend reads every checkpoint, including the original unquantized source. The optional noise pass is off. Allow about 6 GiB for Qwen reference logits in the new output directory. The check compares the per-position KL vectors as well as the reported metrics within each same-rate pair.

## Check the converter with its default BLAS settings

The separate CLI comparison runs `convert.py` in four fresh processes. For this command `run.sh` clears the BLAS overrides and fixed Python hash seed. The other commands keep the controlled settings. Use four different output directories so each repetition starts from scratch.

```bash
export HIP_VISIBLE_DEVICES=0
for item in 0-vanilla 1-half 2-half 3-vanilla; do
    tag=${item#*-}
    ./run.sh "$src/$tag" convert.py -b 3.5 -i "$work/data/qwen" \
        -w "$work/cli-$item-work" -o "$work/cli-$item"
done
for item in 1-half 2-half 3-vanilla; do
    diff -qr "$work/cli-0-vanilla" "$work/cli-$item"
done
./run.sh "$src/vanilla" quality.py "$work/cli-0-vanilla" "$work/cli-1-half" \
    "$work/wiki.txt" "$work/cli-score.json"
```

At 4 bits use `whole` and optionally add `-cb mcg` or `-cb 3inst`. Compare each build with itself first. If repeated checkpoints differ, record the differences and score each distinct checkpoint with `quality.py --allow-differences`.

### Isolate 3INST repeatability

The 4-bit 3INST runs with default math varied even when repeating the same build. First repeat with the controlled math setup used for MUL1. To preserve the original benchmark driver and its recorded hash, change just the codebook in a temporary copy.

```bash
mkdir "$work/three"
cp common.py run.sh "$work/three/"
sed 's/"mul1"/"3inst"/' convert_model.py > "$work/three/convert_3inst.py"
for item in 00-vanilla 01-whole 02-whole 03-vanilla; do
    tag=${item#*-}
    "$work/three/run.sh" "$src/$tag" convert_3inst.py "$work/data/qwen" \
        "$work/three/$item" --bits 4 --rows 250 --columns 2048
    cmp "$work/three/00-vanilla/tensors.json" "$work/three/$item/tensors.json"
    diff -qr "$work/three/00-vanilla/output" "$work/three/$item/output"
done
./run.sh "$src/vanilla" quality.py "$work/three/00-vanilla/output" \
    "$work/three/01-whole/output" "$work/wiki.txt" "$work/three/score.json"
```

Then compare both kernel paths on the same inputs during one conversion with normal math defaults. On gfx1201 the integer patch retains the original dense 4-bit and generic 6-bit kernels. For each batch, [compare_3inst.py](compare_3inst.py) runs the new path, the original path with separate scratch, then the new path again. It compares the index and float bit patterns and stops on the first disagreement. This is a correctness check. It changes the allocation pattern and runtime.

```bash
kit=$PWD
(
    cd "$src/whole"
    export PYTHONPATH="$PWD:$PWD/tests" TORCH_EXTENSIONS_DIR="$PWD/.torch-extensions"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    unset HIPBLAS_WORKSPACE_CONFIG CUBLAS_WORKSPACE_CONFIG ROCBLAS_USE_HIPBLASLT
    unset ROCBLAS_USE_HIPBLASLT_BATCHED ROCBLAS_DEFAULT_ATOMICS_MODE PYTHONHASHSEED EXL3_QT_OPTIMIZED
    python "$kit/compare_3inst.py" "$work/data/qwen" "$work/paired"
)
```

## Compare CUDA device code offline

[cuda_check.py](cuda_check.py) needs the CUDA toolkit with nvcc, a compatible C++ compiler, PyTorch headers and GNU readelf. No NVIDIA device is required. Use the exported source trees. If a toolkit packages its cuBLAS or CCCL headers separately, add an `-I` argument for each include directory.

```bash
headers=$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "include")')
python cuda_check.py "$src" "$work/cuda.json" -I "$headers"
```

The script builds the nine kernel translation units for the target list below. Within each compiler run it compares instruction and per-kernel constant sections by kernel and SM. The integer template adds a trailing boolean, so the script normalizes its mangled name after checking that the boolean is false. The comparison checks stock against the two gfx1201 branches and compares the three encoders together against the corresponding CUDA implementations. The packed fractional change intentionally changes CUDA code, so its comparison is `guard` against `fast`. [Build records](results/builds.json) include the section digests and separate ptxas register and spill counts for the fractional change against stock. These checks cannot measure runtime performance.

## Test the PyTorch 2.13 ROCm wheels

This separate check follows the [upstream wheel workflow](https://github.com/turboderp-org/exllamav3/blob/813d9d3f13379770e260b9178a465fcb75ddf6fc/.github/workflows/build.yml). Use a Python 3.12 environment with PyTorch 2.13.0+rocm10.0.0, the matching ROCm 10.0.0 development tools and libraries, the project dependencies, `build`, `setuptools`, `wheel`, Ninja and pytest. Run the CPU reference and fetch Pythia as above. Use a new export to keep build products separate from the JIT runs.

On gfx1201, install the `device-gfx1201` extra for that PyTorch build. It pulls in both `amd-torch-device-gfx1201` and `amd-torch-device-gfx12-0` at the same version. The torch package alone could identify the GPU here but failed on the first tensor operation. [Wheel records](results/wheels/rocm213-vanilla.json) include the hashes of all three PyTorch packages.

```bash
(
set -eu
kit=$PWD
python -c 'import torch; assert torch.arange(32).cuda().repeat(2, 1).sum().item() == 992'
python prepare.py --export "$work/wheel-src" --builds vanilla all
export BUILD_TARGET=rocm EXLLAMA_EXT_COMPRESS=1
export PYTORCH_ROCM_ARCH='gfx10-1-generic;gfx10-3-generic;gfx11-generic;gfx12-generic'
export ROCBLAS_USE_HIPBLASLT=0 ROCBLAS_DEFAULT_ATOMICS_MODE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HIPBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=1
unset EXLLAMA_NOCOMPILE EXL3_QT_OPTIMIZED
for tag in vanilla all; do (
    cd "$work/wheel-src/$tag"
    python - <<'PY'
from pathlib import Path
p = Path("pyproject.toml")
s = p.read_text()
assert '"torch>=2.6.0"' in s
p.write_text(s.replace('"torch>=2.6.0"', '"torch==2.13.0"', 1))
PY
    HIP_VISIBLE_DEVICES="" python -m build -n --wheel -C--build-option=egg_info \
        -C--build-option=--tag-build=+rocm10.0-torch2.13.0
    dest="$work/installed-$tag"
    python -m zipfile -e dist/*.whl "$dest"
    cp -r tests util convert.py pyproject.toml "$dest/"
    cd "$dest"
    export PYTHONPATH="$PWD:$PWD/tests"
    python -c 'from pathlib import Path; import torch, exllamav3_ext as e; assert Path(e.__file__).parent == Path.cwd()'
    python "$kit/reference.py" "$work/$tag-wheel-ref.json" --baseline "$work/reference.json"
    for group in fractional integer; do
        opts=()
        if [[ $tag == all ]]; then opts=(--baseline "$work/vanilla-wheel-$group.json"); fi
        python "$kit/bench.py" "$group" "$work/$tag-wheel-$group.json" \
            --tiles 521 --pythia "$pythia" "${opts[@]}"
    done
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs --slow --devices 0 \
        tests/kernels/quant tests/conversion tests/modules/embedding/test_embedding_table.py
); done
)
```

Only the first PyTorch requirement is pinned, leaving the optional CUDA extras alone. The test tree is next to the extracted wheel because the upstream test configuration puts its parent on the import path. The wheel records include the package and extension hashes for the builds that ran here. A local build can have different binary hashes. Compare outputs within the local pair.

## Measurement environment

Run each comparison as a mirrored sequence of fresh processes. The `order` field in each [model record](results/models) gives the measured order. Each variant ran twice, and shared stock runs are reported only once per comparison. The 3.5 and 4 bpw runs include both devices for Qwen2.5 and GPU 1 for TinyLlama. No full conversion used both devices at once. The separate [split test](split.py) covers the two-device path.

The runtime tests used two Radeon AI PRO R9700 cards, both gfx1201, with respective board limits of 330 W and 300 W. The host has a Ryzen 5 9600X. Python 3.12.13, PyTorch 2.11.0+rocm10.0.0, HIP 7.15.26333, AMD Clang 23, NumPy 2.5.3 and safetensors 0.8.0 were used. See [common.py](common.py) and [run.sh](run.sh) for the controlled math settings and seeds. Comparisons on a board ran serially. The other board and CPU were sometimes busy with other checks. Small timing differences deserve caution.

The compile checks used nvcc 12.8.93 with Torch 2.11 headers and 13.2.86 with Torch 2.13 headers. They targeted sm_75, 80, 86, 89, 90, 100 and 120 with compute_120 PTX. The ROCm family targets match the upstream workflow. Additional HIP compilation covered gfx90a, gfx942, gfx950, gfx1030, gfx1100 and gfx1200. Only gfx1201 had runtime tests.
