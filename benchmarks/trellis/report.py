"""Check the recorded comparisons and reproduce the timing summaries with Python alone."""

import argparse
import hashlib
import io
import itertools
import json
import math
from collections import Counter, defaultdict
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
STOCK = "vanilla"
TILE_BATCHES = (1, 17, 32, 33, 64, 96, 128, 131, 256, 513)
# Quantized body and head weight counts, output tensor count, and tokenizer vocabulary.
MODELS = {
    "qwen": (357826560, 136134656, 798, 151665),
    "tiny": (968884224, 65536000, 666, 32000),
}


def configurations(folder):
    if folder.name.startswith("fractional-"):
        return {"1.5-mul1", "2.5-mul1", "3.5-mul1"}
    assert folder.name.startswith("integer-")
    return {f"{k}-{book}" for k in range(1, 9) for book in ("mul1", "3inst", "mcg")}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_build(tag, env, override=None):
    entry = read(RESULTS / "builds.json")["binaries"][tag]
    for field in ("extension", "quantize_py"):
        assert env[field] == entry[field], (tag, field)
    assert env["override"] == override and env["arch"].split(":")[0] == "gfx1201"


def cases(folder):
    paths = sorted(folder.glob("*.json"))
    assert paths and paths[0].stem == "00-vanilla"
    for path in paths:
        tag = path.stem.split("-", 1)[1]
        trial = read(path)
        check_build(tag, trial["environment"])
        if "tiles" in trial:
            assert trial["tiles"] == 4099
        yield tag, trial["cases"]


def tile_results(folder):
    groups = defaultdict(list)
    trials = list(cases(folder))
    names = [t for t, _ in trials]
    assert names == names[::-1] and all(names.count(name) == 2 for name in names)
    for tag, data in trials:
        groups[tag].append(data)
    baseline = groups[STOCK][0]
    assert set(baseline) == configurations(folder)
    for tag, runs in groups.items():
        for run in runs:
            assert run.keys() == baseline.keys()
            for key, result in run.items():
                assert result["checks"] == baseline[key]["checks"], (folder.name, tag, key)
                assert result["scratch"] == runs[0][key]["scratch"]
        for key in baseline:
            # Average the per-process medians so the run in each direction has equal weight.
            tiles, matrices = {}, {}
            for kind, output in (("tile_ms", tiles), ("matrix_ms", matrices)):
                for size in baseline[key][kind]:
                    samples = [run[key][kind][size] for run in runs]
                    assert all(len(a) == (5 if kind == "tile_ms" else 3) and min(a) > 0 for a in samples)
                    output[size] = mean(map(median, samples))
            assert set(tiles) == set(map(str, TILE_BATCHES))
            assert set(matrices) == {"attention.query_key_value", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"}
            yield tag, key, runs[0][key]["scratch"] / 2**20, tiles, matrices


def print_tiles(folder):
    base = {}
    print(folder.name, "build, rate-book, MiB, ms/128 tiles, speedup, ms/three projections, speedup")
    for tag, name, mib, times, matrices in tile_results(folder):
        tile = times["128"]
        layers = sum(matrices.values())
        if tag == STOCK:
            base[name] = tile, layers
        a, b = base[name]
        print(f"{tag} {name} {mib:g} {tile:.4f} {a / tile:.3f}x {layers:.2f} {b / layers:.3f}x")


def conversions(data):
    order = data["order"]
    records = data["records"]
    assert order == order[::-1] == [r["tag"] for r in records]
    assert data["driver"] == digest(ROOT / "convert_model.py")
    assert data["reader"] == STOCK and data["identical"]
    binaries = read(RESULTS / "builds.json")["binaries"]
    assert data["revisions"].keys() == set(order)
    for tag, revision in data["revisions"].items():
        # Temporary merge commits are identified by their trees, checked in prepare.py.
        if binaries[tag]["commit"]:
            assert revision == binaries[tag]["commit"]
    base = next(r for r in records if r["tag"] == STOCK)
    groups = defaultdict(list)
    model = read(ROOT / "inputs.json")[data["model"]]["files"]
    assert base["source_weights"] == model["model.safetensors"]
    assert base["source_config"] == model["config.json"]
    assert base["rows"] == 250 and base["columns"] == 2048 and base["max_module"] is None
    assert base["recipe"] == (digest(ROOT / "alternating.yaml") if data["rate"] == "mixed" else None)
    body, head, tensors, vocab = MODELS[data["model"]]
    assert base["tensor_count"] == tensors
    rates = Counter({"6.0": head})
    if data["rate"] == "mixed":
        rates.update({"3.0": body // 2, "4.0": body // 2})
    else:
        assert base["bits"] == float(data["rate"])
        rates[str(float(data["rate"]))] += body
    assert base["rates"] == rates
    for r in records:
        for field in (
            "bits",
            "max_module",
            "source_config",
            "source_weights",
            "rows",
            "columns",
            "recipe",
            "rates",
            "files",
            "tensor_count",
            "tensor_manifest",
            "converter",
        ):
            assert r[field] == base[field], (r["folder"], field)
        check_build(r["tag"], r["environment"])
        assert r["elapsed_s"] > 0 and r["board"]["watt_hours"] > 0
        groups[r["tag"]].append(r)
    checked = set()
    for folder, q in data["quality"].items():
        assert (q["rows"], q["length"], q["vocab"]) == (100, 2048, vocab)
        assert q["reader"] == base["environment"]
        assert q["files"] == [base["files"], base["files"]]
        assert not q["different_logit_rows"] and q["baseline"] == q["candidate"]
        assert q["logits_checked"] == q["rows"] * q["length"] * q["vocab"]
        assert q["predictions"] == q["rows"] * (q["length"] - 1) == 204700
        assert math.isclose(math.exp(q["baseline"]["nll"]), q["baseline"]["perplexity"])
        checked.add(folder.split("-", 1)[1])
    assert checked == set(groups) - {STOCK}
    assert all(len(runs) == 2 for runs in groups.values())
    return groups


def check_energy(path, records):
    samples = read(RESULTS / "power" / path.name)
    assert set(samples) == {r["folder"] for r in records}
    for rec in records:
        series = samples[rec["folder"]]
        duration = rec["elapsed_s"]
        assert len(series) == rec["board"]["samples"]
        assert series[0][0] <= 0 < duration <= series[-1][0]
        times = [max(0, min(t, duration)) for t, _ in series]
        power = [w for _, w in series]
        assert all(0 <= w < 500 for w in power)
        gaps = [b - a for a, b in itertools.pairwise(times)]
        assert min(gaps) >= 0 and max(gaps) == rec["board"]["max_gap_s"] <= 2
        joules = sum(dt * (a + b) / 2 for dt, a, b in zip(gaps, power, power[1:]))
        assert math.isclose(joules / 3600, rec["board"]["watt_hours"], rel_tol=1e-7)


def print_conversions(path):
    data = read(path)
    groups = conversions(data)
    check_energy(path, data["records"])
    quality = next(iter(data["quality"].values()))
    print(path.stem, "PPL", quality["baseline"]["perplexity"], "logits", quality["logits_checked"])
    wall = mean(r["elapsed_s"] for r in groups[STOCK])
    energy = mean(r["board"]["watt_hours"] for r in groups[STOCK])
    for tag, runs in groups.items():
        seconds = mean(r["elapsed_s"] for r in runs)
        wh = mean(r["board"]["watt_hours"] for r in runs)
        peak = max(r["peak_bytes"] for r in runs) / 2**20
        print(
            f"  {tag} n={len(runs)} {seconds:.2f}s {wall / seconds:.3f}x {wh:.3f}Wh "
            f"{100 * (wh / energy - 1):+.1f}% energy {peak:.1f} MiB peak"
        )


def memory(folder):
    ref = read(folder / "vanilla.json")["cases"]
    assert len(ref) == 11
    for path in sorted(folder.glob("*.json")):
        data = read(path)
        check_build(path.stem, data["environment"])
        assert data["cases"].keys() == ref.keys()
        for k, trial in data["cases"].items():
            assert trial["checks"] == ref[k]["checks"] and 0 < trial["released"] <= trial["peak"]
            if k in ("1.5", "2.5", "3.5") and path.stem in ("vanilla", "guard"):
                print(
                    folder.name,
                    path.stem,
                    k,
                    "peak and released MiB",
                    round(trial["peak"] / 2**20, 2),
                    round(trial["released"] / 2**20, 2),
                )


def check_scales(folder):
    timings = defaultdict(list)
    for i, tag in enumerate((STOCK, "stable", "stable", STOCK)):
        data = read(folder / f"cost-{i}-{tag}.json")
        check_build(tag, data["environment"])
        for size, row in data["cases"].items():
            timings[size].append(row)
    assert len(timings) == 5
    for size, rows in timings.items():
        a, b, c, d = rows
        assert len({row["bytes"] for row in rows}) == 1
        assert b["sample"] == c["sample"]
        baseline = mean(median(r["ms"]) for r in (a, d))
        stable = mean(median(r["ms"]) for r in (b, c))
        print(folder.name, size, "ms", round(baseline, 4), "->", round(stable, 4))
    for tag in (STOCK, "stable"):
        layer = read(folder / f"layer-{tag}.json")
        check_build(tag, layer["environment"])
        results = layer["results"]
        assert len(results) == 16
        if tag == "stable":
            assert all(row == results[0] for row in results)
        print(folder.name, tag, "distinct packed layers", len({row["fields"]["trellis"] for row in results}))


def check_reference():
    root = RESULTS / "reference"
    ref = read(root / "cpu.json")
    assert len(ref["cases"]) == 27 and ref["tiles"] == 5
    for board in ("g0", "g1"):
        for name in (
            STOCK,
            "guard",
            "half",
            "whole",
            "stable",
            "capacity",
            "fast",
            "all",
            "suite",
            "familyfinal",
        ):
            results = read(root / board / (name + ".json"))
            check_build(name, results.pop("environment"))
            assert results == ref, (board, name)
        print(board, "all ten builds match the CPU search on 27 configurations")


def check_source():
    runs = [read(p) for p in (RESULTS / "models").glob("*.json")]
    seen = {}
    for path in sorted((RESULTS / "source").glob("*.json")):
        trial = read(path)
        model, rate = trial["model"], trial["rate"]
        check_build(STOCK, trial["reader"])
        assert trial["input_revision"] == read(ROOT / "inputs.json")[model]["revision"]
        assert (model, rate) not in seen
        seen[model, rate] = trial
        assert set(trial["rates"]) == {str(float(rate)), "6.0"}
        matches = [
            q
            for run in runs
            if (run["model"], run["rate"], run["board"]) == (model, rate, trial["board"])
            if all(record["rates"] == trial["rates"] for record in run["records"])
            for q in run["quality"].values()
            if q["tokens"] == trial["tokens"] and q["files"] == [trial["files"], trial["files"]]
        ]
        assert matches
        for q in matches:
            assert q["reader"] == trial["reader"] and q["vocab"] == trial["vocab"]
            assert all(trial["quant"][key] == val for key, val in q["baseline"].items())
        for key in ("source", "quant"):
            score = trial[key]
            assert len(score["row_loss"]) == len(score["row_hits"]) == 100
            assert score["predictions"] == 204700
            assert score["hits"] == sum(score["row_hits"])
            assert all(0 <= n <= 2047 for n in score["row_hits"])
            assert math.isclose(sum(score["row_loss"]) / 204700, score["nll"])
            assert math.isclose(math.exp(score["nll"]), score["perplexity"])
        assert len(trial["kl_rows"]) == len(trial["argmax_matches"]) == 100
        assert all(0 <= n <= 2047 for n in trial["argmax_matches"])
        assert trial["argmax_share"] == sum(trial["argmax_matches"]) / 204700
        assert math.isclose(mean(trial["kl_rows"]), trial["kl_source_to_quant"])
        assert math.isclose(mean(trial["kl_rows"][:10]), trial["first_ten_kl"], abs_tol=1e-6)
        print(model, rate, "stock vs source", trial["quant"]["perplexity"], trial["kl_source_to_quant"])
    qwen_rates = {"1.5", "2.5", "3", "3.5", "4", "5", "6"}
    assert {rate for model, rate in seen if model == "qwen"} == qwen_rates
    assert len(seen) == len(qwen_rates) + 2
    for model in ("qwen", "tiny"):
        a, b = seen[model, "3.5"], seen[model, "4"]
        assert a["source"] == b["source"] and a["tokens"] == b["tokens"]
        assert a["rates"]["3.5"] == b["rates"]["4.0"] and a["rates"]["6.0"] == b["rates"]["6.0"]
        for (name, _), trial in seen.items():
            if name == model:
                assert a["source"] == trial["source"] and a["tokens"] == trial["tokens"]
                assert sum(a["rates"].values()) == sum(trial["rates"].values())


def check_qbench():
    seen = set()
    records = [read(p) for p in (RESULTS / "models").glob("*.json")]
    for path in sorted((RESULTS / "qbench").glob("*.json")):
        trial = read(path)
        check_build(STOCK, trial["reader"])
        model = trial["model"]
        seen.add(model)
        assert trial["source"] == read(ROOT / "inputs.json")[model]["files"]["model.safetensors"]
        assert trial["predictions"] == 20470 and trial["distributions"] == 20480
        assert math.isfinite(trial["scores"]["source"]["ppl"])
        for rate, a, b in (("3.5", "stock35", "half35"), ("4", "stock40", "whole40")):
            stock = trial["scores"][a]
            assert stock == trial["scores"][b] and not stock.get("nonfinite_share")
            assert trial["files"][a] == trial["files"][b]
            assert 0 <= stock["kld_median"] <= stock["kld_p90"] and stock["kld"] >= 0
            x, y = trial["vectors"][a]
            assert x == y and len(bytes.fromhex(x)) == 32
            for name in (a, b):
                entry = trial["checkpoints"][name]
                assert any(
                    rec["tag"] == entry["tag"]
                    and rec["tensor_manifest"] == entry["manifest"]
                    and rec["files"] == trial["files"][name]
                    for run in records
                    if run["model"] == model and run["rate"] == rate
                    for rec in run["records"]
                )
            print("qbench", model, rate, "PPL", stock["ppl"], "mean KL", stock["kld"])
    assert seen == {"qwen", "tiny"}


def check_compilers():
    builds = read(RESULTS / "builds.json")
    for compiler, checks in builds["nvcc"].items():
        targets = checks["targets"]
        assert set(targets) == {"75", "80", "86", "89", "90", "100", "120"}
        objects = checks["device_sections"]
        assert len(objects) == 9
        fractional = objects["quantize_tiles_frac_inst.cu"]
        for original, changed in (("vanilla", "half"), ("guard", "fast")):
            assert fractional[original] == fractional[changed]
            assert fractional[original]["kernels"] == 3 * len(targets)
        for k in range(1, 9):
            unit = objects[f"quantize_tiles_inst_k{k}.cu"]
            assert unit["vanilla"] == unit["whole"] == unit["fast"]
            assert unit["vanilla"]["kernels"] == 8 * len(targets)
        for target in targets:
            stock = checks["checks"]["vanilla"]["fractional"]["sm_" + target]
            for tag in ("guard", "fast"):
                candidate = checks["checks"][tag]["fractional"]["sm_" + target]
                assert set(candidate) == set(stock) == {"1.5", "2.5", "3.5"}
                for rate, stats in candidate.items():
                    assert stats["spill_stores"] == stats["spill_loads"] == stats["stack"] == 0
                    assert 0 < stats["registers"] <= stock[rate]["registers"]
        print("nvcc", compiler, "matched CUDA code for gfx1201 changes on", len(targets), "targets")


def check_packages():
    for group, count in (("fractional", 3), ("integer", 24)):
        a, b = (read(RESULTS / "wheels" / f"{kind}-{group}.json") for kind in ("native", "jit"))
        check_build("all", a["environment"])
        assert b["environment"]["quantize_py"] == a["environment"]["quantize_py"]
        assert a["wheel"]["sha256"] != b["wheel"]["sha256"]
        assert a["tiles"] == b["tiles"] == 521
        assert len(a["cases"]) == count and a["cases"].keys() == b["cases"].keys()
        for key, r in a["cases"].items():
            assert b["cases"][key]["checks"] == r["checks"]
    print("The native and JIT wheels agree on 27 configurations")

    root = RESULTS / "wheels"
    builds = read(RESULTS / "builds.json")["binaries"]
    cpu = read(RESULTS / "reference/cpu.json")
    rebuilt = read(root / "rebuilds.json")
    assert set(rebuilt) == {STOCK, "guard", "half", "whole", "stable", "capacity", "fast", "all", "suite"}
    for tag, reference in rebuilt.items():
        env = reference.pop("environment")
        assert reference == cpu and env["quantize_py"] == builds[tag]["quantize_py"]
        assert env["torch"] == "2.11.0+rocm10.0.0" and env["override"] is None
    print("Clean exports of nine builds match the CPU search")

    baseline = None
    for tag in (STOCK, "all"):
        data = read(root / f"rocm213-{tag}.json")
        wheel = data["wheel"]
        assert wheel["tree"] == builds[tag]["tree"] and wheel["requirement"] == "torch==2.13.0"
        assert wheel["arch"] == ["gfx10-1-generic", "gfx10-3-generic", "gfx11-generic", "gfx12-generic"]
        env = data["reference"].pop("environment")
        assert env["extension"] == wheel["extension"] and env["quantize_py"] == builds[tag]["quantize_py"]
        assert env["torch"] == "2.13.0+rocm10.0.0" and env["override"] is None
        assert set(data["device_wheels"]) == {
            f"amd_torch_device_{target}-{env['torch']}-cp312-cp312-linux_x86_64.whl"
            for target in ("gfx1201", "gfx12_0")
        }
        assert all(len(value) == 64 for value in data["device_wheels"].values())
        assert env["arch"].split(":")[0] == "gfx1201" and data["reference"] == cpu
        tests = data["tests"]
        assert tests["passed"] > 0 and tests["skipped"]
        for group in ("fractional", "integer"):
            trial = data[group]
            assert trial["tiles"] == 521 and trial["environment"] == env
            assert set(trial["checks"]) == configurations(Path(group + "-g0"))
            if baseline:
                assert trial["checks"] == baseline[group]["checks"]
        if baseline:
            assert data["torch_wheel"] == baseline["torch_wheel"]
            assert data["device_wheels"] == baseline["device_wheels"]
            assert wheel["extension"] != baseline["wheel"]["extension"]
        baseline = data
        print("PyTorch 2.13 ROCm wheel", tag, tests)


def check_audit(path):
    trial = read(path)
    check_build("fast" if path.stem.endswith("-g1") else STOCK, trial["environment"])
    counts, ties = trial["counts"], trial["ties"]
    assert counts.get("with_ties", 0) == len(ties)
    assert counts.get("different_samples", 0) == sum(t["ranked"] != t["sampled"] for t in ties)
    assert counts.get("vary_across_calls", 0) == sum(t["distinct_tails"] > 1 for t in ties)
    assert counts.get("at_cutoff", 0) <= len(ties) <= counts["calls"]
    print(path.stem, "sampled calls with ties", len(ties), "of", counts["calls"])


def check_direct(path):
    trial = read(path)
    builds = read(RESULTS / "builds.json")["binaries"]
    runs = trial["records"]
    assert len(runs) == 4 and runs[0]["tag"] == runs[-1]["tag"] == STOCK
    assert runs[1]["tag"] == runs[2]["tag"] != STOCK
    options = runs[0]["options"]
    assert options[:2] in (["-b", "4"], ["-b", "3.5"])
    assert ("-d" in options) == (trial["mode"] == "dual")
    expected = {str(float(options[1])): MODELS["qwen"][0], "6.0": MODELS["qwen"][1]}
    for r in runs:
        assert r["sha"] == builds[r["tag"]]["extension"]
        assert r["revision"] == builds[r["tag"]]["commit"]
        assert r["options"] == options and r["rates"] == expected
        count = 629 if "3inst" in r["options"] else 798
        assert r["tensor_count"] == count
        assert r["seconds"] > 0

    def equal(i, j):
        return all(runs[i][k] == runs[j][k] for k in ("files", "tensor_manifest"))

    scores = trial["quality"]
    assert runs[1]["folder"] in scores
    for folder, q in scores.items():
        check_build(STOCK, q["reader"])
        candidate = next(r for r in runs if r["folder"] == folder)
        assert q["files"] == [runs[0]["files"], candidate["files"]]
        assert q["predictions"] == 204700 and q["logits_checked"] == 204800 * 151665
    assert trial["checks"] == {
        "baseline_repeat": equal(0, 3),
        "candidate_repeat": equal(1, 2),
        "cross": equal(0, 1),
        "logits": all(
            not q["different_logit_rows"] and q["baseline"] == q["candidate"] for q in scores.values()
        ),
    }
    if "3inst" in options:
        # Reproduce the observed failure of default-math repeatability, including stock vs stock.
        assert not any(trial["checks"].values())
        assert scores.keys() == {r["folder"] for r in runs[1:]}
        assert all(q["different_logit_rows"] == list(range(100)) for q in scores.values())
        assert all(q["baseline"] == scores[runs[1]["folder"]]["baseline"] for q in scores.values())
        files = [RESULTS / "3inst/default" / (r["folder"] + ".json") for r in runs]
        assert [digest(p) for p in files] == [r["tensor_manifest"] for r in runs]
        a, b, c, d = map(read, files)
        assert a.keys() == b.keys() == c.keys() == d.keys() and len(a) == 629
        assert {k for k in a if a[k] != d[k]} == {"lm_head.suh", "lm_head.svh"}
        assert sum(b[k] != c[k] for k in b) == 497
        layer = [k for k in b if k.startswith("model.layers.0.")]
        streams = [k for k in layer if k.endswith(".trellis")]
        assert len(streams) == 7 and all(a[k] == b[k] == c[k] == d[k] for k in streams)
        assert Counter(k.rsplit(".", 1)[1] for k in layer if b[k] != c[k]) == {"suh": 6, "svh": 5}
    else:
        assert all(trial["checks"].values()), path
    print(path.stem, trial["checks"])


def check_3inst():
    controlled = read(RESULTS / "3inst/controlled.json")
    driver = (ROOT / "convert_model.py").read_bytes().replace(b'"mul1"', b'"3inst"')
    assert controlled["driver"] == hashlib.sha256(driver).hexdigest()
    runs = controlled["runs"]
    assert sorted(runs) == ["00-vanilla", "01-whole", "02-whole", "03-vanilla"]
    stock = runs["00-vanilla"]
    inputs = read(ROOT / "inputs.json")["qwen"]["files"]
    assert stock["rates"] == {"4.0": MODELS["qwen"][0], "6.0": MODELS["qwen"][1]}
    for name, rec in runs.items():
        check_build(name.split("-")[1], rec["environment"])
        assert rec["source_weights"] == inputs["model.safetensors"]
        assert rec["source_config"] == inputs["config.json"]
        assert (rec["rows"], rec["columns"], rec["tensor_count"]) == (250, 2048, 629)
        assert all(rec[k] == stock[k] for k in ("rates", "tensor_manifest", "files", "converter"))
    q = controlled["quality"]
    check_build(STOCK, q["reader"])
    assert q["files"] == [stock["files"]] * 2 and q["predictions"] == 204700
    assert q["logits_checked"] == 204800 * 151665
    assert not q["different_logit_rows"] and q["baseline"] == q["candidate"]
    paired = read(RESULTS / "3inst/same-tiles.json")
    check_build("whole", paired["environment"])
    assert paired["script"] == digest(ROOT / "compare_3inst.py")
    assert paired["source"] == inputs["model.safetensors"] and paired["rates"] == stock["rates"]
    assert paired["calls"].keys() == paired["tiles"].keys() == {"4", "6"}
    for k in ("4", "6"):
        assert paired["calls"][k] > 0 and paired["tiles"][k] * 256 >= stock["rates"][k + ".0"]
    print("3INST controlled conversions and paired live calls", paired["calls"])


def check_capacity():
    keys = {f"{k}-{cb}-256" for k in range(1, 9) for cb in ("3inst", "mcg", "mul1")}
    keys.update(f"{k}-mul1-258" for k in range(1, 9))
    keys.update(("1-mul1-512", "3-mul1-1024", "6-mul1-4096", "7-mul1-4096"))
    for board in ("g0", "g1"):
        root = RESULTS / "capacity" / board
        for mode, override in (("default", None), ("generic", "0")):
            base, new = [read(root / f"{mode}-{tag}.json") for tag in (STOCK, "capacity")]
            check_build(STOCK, base["environment"], override)
            check_build("capacity", new["environment"], override)
            assert base["cases"].keys() == new["cases"].keys() == keys
            smaller = 0
            for key, a in base["cases"].items():
                b = new["cases"][key]
                k, book, length = key.split("-")
                k, length = int(k), int(length)
                optimized = mode == "default" and k != 6 and (k != 7 or book != "mul1")
                assert a["optimized"] == b["optimized"] == optimized
                assert a["count"] == b["count"] > a["wave"] == b["wave"] > 0
                assert b["rows"] == min(a["wave"], a["rows"])
                assert a["hashes"] == b["hashes"]
                hashes = {"values", "input", "indices"}
                if length == 256:
                    hashes.add("packed")
                assert a["hashes"].keys() == hashes
                assert b["allocated_bytes"] <= a["allocated_bytes"]
                for row in (a, b):
                    elements = (65536 >> k) * row["rows"]
                    if optimized:
                        expected = 2 + elements * length // (8 if k == 1 else 1)
                    else:
                        expected = 2 * elements * (length + 2)
                    assert row["allocated_bytes"] >= row["scratch_bytes"] == expected
                if optimized:
                    assert a["rows"] == b["rows"]
                smaller += int(b["scratch_bytes"] < a["scratch_bytes"])
            assert smaller
            print(board, mode, len(keys), "integer cases matched,", smaller, "used less scratch")


def check_extra():
    for folder in sorted((RESULTS / "half_patterns").iterdir()):
        pairs = list(cases(folder))
        assert set(pairs[0][1]) == {"constant", "0", "127", "128", "255"}
        for trial in pairs[0][1].values():
            assert set(trial) == {"input"} | configurations(folder)
        assert len(pairs) > 1 and all(data == pairs[0][1] for _, data in pairs)
        print(folder.name, "binary16 input checks passed")
    files = sorted((RESULTS / "split").glob("*.json"))
    signals = read(RESULTS / "split/vanilla.json")["signals"]
    assert {p.stem for p in files} == {
        STOCK,
        "guard",
        "half",
        "whole",
        "stable",
        "capacity",
        "fast",
        "all",
        "suite",
    }
    assert len(signals) == 54
    for p in files:
        trial = read(p)
        check_build(p.stem, trial["environment"])
        assert trial["signals"] == signals
    print(len(files), "builds matched with either primary GPU")
    for folder in sorted((RESULTS / "scale").iterdir()):
        check_scales(folder)
        a, b = (read(folder / f"ties-{tag}.json") for tag in (STOCK, "stable"))
        check_build(STOCK, a["environment"])
        check_build("stable", b["environment"])
        assert a["repeats"] == b["repeats"] == 64
        for levels, row in a["cases"].items():
            other = b["cases"][levels]
            assert row["weight"] == other["weight"]
            assert other["sample_sequences"] == other["fitted_scales"] == 1
            if levels == "4096":
                assert row == other
            print(folder.name, levels, "levels, distinct fitted scales", row["fitted_scales"], "->", 1)


def verify():
    folders = {f"{family}-g{i}" for family in ("fractional", "integer") for i in (0, 1)}
    assert {d.name for d in (RESULTS / "bench").iterdir()} == folders
    assert {d.name for d in (RESULTS / "half_patterns").iterdir()} == folders
    for directory in sorted((RESULTS / "bench").iterdir()):
        print_tiles(directory)
    tokens = {}
    primary = []
    count = 0
    for file in sorted((RESULTS / "models").glob("*.json")):
        results = read(file)
        count += len(results["records"])
        if file.stem in {"rdna35-g0", "rdna35-g1", "rdna40-g0", "rdna40-g1", "tiny35-g1", "tiny40-g1"}:
            primary.append(file)
        for q in results["quality"].values():
            assert q["tokens"] == tokens.setdefault(results["model"], q["tokens"])
        print_conversions(file)
    assert len(primary) == 6 and len(list((RESULTS / "models").glob("*.json"))) == 19
    for directory in sorted((RESULTS / "memory").iterdir()):
        memory(directory)
    for path in sorted((RESULTS / "scale_audit").glob("*.json")):
        check_audit(path)
    direct = sorted((RESULTS / "direct").glob("*.json"))
    assert {path.stem for path in direct} == {
        "cli-g0-3.5-mul1-half",
        "cli-g1-4-mul1-whole",
        "cli-g1-4-3inst-whole",
        "cli-g1-4-mcg-whole",
    }
    for path in direct:
        check_direct(path)
    check_3inst()
    check_reference()
    check_source()
    check_qbench()
    check_compilers()
    check_packages()
    check_capacity()
    check_extra()
    return count, primary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="Show every comparison")
    args = parser.parse_args()
    with nullcontext() if args.verbose else redirect_stdout(io.StringIO()):
        count, primary = verify()
    print(f"Verified records for {count} timed MUL1 conversions, 27 kernel configurations and two boards.")
    print("Separate default-math 3INST runs varied on both builds. See RESULTS.md for the paired checks.")
    if not args.verbose:
        print("3.5 and 4 bpw, same PPL and logits within each comparison")
        for path in primary:
            print_conversions(path)
