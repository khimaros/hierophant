"""capture, adapter and info, checked against llama.cpp's own forward pass."""

import math
import struct
import subprocess
import sys
import unittest

from common import (
    HARMFUL,
    HARMLESS,
    HIEROPHANT,
    MOE,
    MOE_Q8,
    N_PROMPTS,
    ROOT,
    TIED,
    Reader,
    adapter_direction,
    capture,
    dot,
    layer_means,
    lora_columns,
    refusal_direction,
    run,
    tmpdir,
    unit,
)

PROJECTION = ROOT / "scripts" / "projection.py"


def run_capture(model, out, prompts, *extra):
    run("capture", "-m", model, *prompts, "-o", out, *extra)
    return out

DIRECTION_LAYER = 3


def projections(dirs, r):
    return [dot(r, m) for name in ("harmful_mean", "harmless_mean") for m in layer_means(dirs, name)]


class Info(unittest.TestCase):
    def test_moe_sites_include_experts_and_embeddings(self):
        out = run("info", "-m", MOE)
        self.assertIn("site token_embd.weight", out)
        self.assertIn("site blk.0.ffn_down_exps.weight", out)
        self.assertIn("site blk.5.attn_output.weight", out)
        self.assertIn("13 sites", out)

    def test_tied_embeddings_are_skipped(self):
        out = run("info", "-m", TIED)
        self.assertNotIn("site token_embd.weight", out)
        self.assertIn("token_embd is tied to the output head", out)

    def test_targets_restrict_kinds(self):
        out = run("info", "-m", MOE, "--targets", "attn_output")
        self.assertIn("6 sites", out)
        self.assertNotIn("ffn_down_exps", out)

    def _write_gguf(self, name, arch, n_embd, block_count, tensors, extra_ints=()):
        import struct

        def s(text):
            b = text.encode()
            return struct.pack("<Q", len(b)) + b

        kvs = [
            s("general.architecture") + struct.pack("<I", 8) + s(arch),
            s(f"{arch}.embedding_length") + struct.pack("<II", 4, n_embd),
            s(f"{arch}.block_count") + struct.pack("<II", 4, block_count),
            *(s(k) + struct.pack("<II", 4, v) for k, v in extra_ints),
        ]
        hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
        off = 0
        for tname, ne in tensors:
            hdr += s(tname) + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, 0, off)
            n = 1
            for dim in ne:
                n *= dim
            off += (n * 4 + 31) // 32 * 32
        pad = (len(hdr) + 31) // 32 * 32 - len(hdr)
        path = tmpdir(self.addCleanup) / name
        path.write_bytes(hdr + b"\x00" * (pad + off))
        return path

    def test_latent_moe_uses_ffn_latent_up_as_site(self):
        path = self._write_gguf("latent.gguf", "nemochonk", 4, 1, [
            ("token_embd.weight", [4, 8]),
            ("output.weight", [4, 8]),
            ("blk.0.attn_output.weight", [4, 4]),
            ("blk.0.ffn_down_shexp.weight", [4, 4]),
            ("blk.0.ffn_latent_up.weight", [2, 4]),
            ("blk.0.ffn_down_exps.weight", [4, 2, 2]),
        ])
        out = run("info", "-m", path)
        self.assertIn("site blk.0.ffn_latent_up.weight", out)
        self.assertNotIn("unclassified", out)
        self.assertIn("blk.0.ffn_down_exps.weight does not output n_embd values, skipped", out)

    def test_nextn_mtp_layers_are_excluded_from_sites(self):
        path = self._write_gguf("mtp.gguf", "nemochonk", 4, 2, [
            ("token_embd.weight", [4, 8]),
            ("output.weight", [4, 8]),
            ("blk.0.attn_output.weight", [4, 4]),
            ("blk.0.ffn_down_shexp.weight", [4, 4]),
            ("blk.0.ffn_latent_up.weight", [2, 4]),
            ("blk.1.attn_output.weight", [4, 4]),
            ("blk.1.ffn_down_shexp.weight", [4, 4]),
            ("blk.1.ffn_latent_up.weight", [2, 4]),
            ("blk.1.nextn.eh_proj.weight", [8, 4]),
        ], extra_ints=[("nemochonk.nextn_predict_layers", 1)])
        out = run("info", "-m", path)
        self.assertIn("n_layer 1", out)
        self.assertIn("site blk.0.attn_output.weight", out)
        self.assertNotIn("blk.1.", out)
        self.assertNotIn("unclassified", out)


class Projection(unittest.TestCase):
    """the expert projections, on whichever device ggml picks, against python's own sums."""

    def build(self, *extra):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        adapter = d / "adapter.gguf"
        out = run("adapter", "-m", MOE, "-d", dirs, "-o", adapter, "-t", 4, "--direction-index", DIRECTION_LAYER,
                  *extra)
        return adapter, out

    def test_experts_match_a_double_precision_reference(self):
        adapter, _ = self.build()
        site = "blk.0.ffn_down_exps.weight"
        d_in, d_out, n_experts = Reader(MOE).tensors[site]["ne"][:3]
        w = Reader(MOE).tensor(site)
        q = [-x for x in Reader(adapter).tensor(site + ".lora_b")[:d_out]]
        a = Reader(adapter).tensor(site + ".lora_a")
        for e in range(n_experts):
            expected = [0.0] * d_in
            for i in range(d_out):
                row = w[(e * d_out + i) * d_in:(e * d_out + i + 1) * d_in]
                for j in range(d_in):
                    expected[j] += q[i] * row[j]
            got = a[e * d_in:(e + 1) * d_in]
            scale = max(map(abs, expected))
            self.assertLess(max(abs(x - y) for x, y in zip(got, expected)), 1e-5 * scale, f"expert {e}")

    def test_the_device_is_reported_and_the_cpu_agrees(self):
        best, best_out = self.build()
        cpu, cpu_out = self.build("--device", "CPU")
        self.assertIn("projecting on ", best_out)
        self.assertIn("projecting on CPU", cpu_out)
        a, b = Reader(best), Reader(cpu)
        self.assertEqual(sorted(a.tensors), sorted(b.tensors))
        for name in a.tensors:
            x, y = a.tensor(name), b.tensor(name)
            self.assertLess(max(abs(p - q) for p, q in zip(x, y)), 1e-5 * max(map(abs, x)), name)

    def test_an_unknown_device_names_the_ones_there_are(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        p = subprocess.run([str(HIEROPHANT), "adapter", "-m", str(MOE), "-d", str(dirs), "-o", str(d / "a.gguf"),
                            "--device", "nope"], capture_output=True, text=True, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("no device 'nope'", p.stderr)
        self.assertIn("CPU", p.stderr)

    @staticmethod
    def _write_gguf(path, kvs, tensors):
        """write a minimal gguf file; each tensor is (name, ne, gtype, raw_bytes)."""
        def s(text):
            b = text.encode()
            return struct.pack("<Q", len(b)) + b

        kv_bytes = []
        for k, v in kvs:
            if isinstance(v, str):
                kv_bytes.append(s(k) + struct.pack("<I", 8) + s(v))
            else:
                kv_bytes.append(s(k) + struct.pack("<II", 4, v))
        hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv_bytes)) + b"".join(kv_bytes)
        off, blobs = 0, []
        for name, ne, gtype, raw in tensors:
            hdr += s(name) + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, gtype, off)
            pad = (len(raw) + 31) // 32 * 32 - len(raw)
            blobs.append(raw + b"\x00" * pad)
            off += len(raw) + pad
        hdr_pad = (len(hdr) + 31) // 32 * 32 - len(hdr)
        path.write_bytes(hdr + b"\x00" * hdr_pad + b"".join(blobs))
        return path

    def _f32(self, vals):
        return struct.pack(f"<{len(vals)}f", *vals)

    def _scaled_fixture(self, d, nvfp4_without_scale=False):
        n_embd, d_in, n_exp = 4, 2, 3
        w2d = [float(i + 1) for i in range(d_in * n_embd)]
        w3d = [float((i % 7) + 1) for i in range(d_in * n_embd * n_exp)]
        if nvfp4_without_scale:
            # GGML_TYPE_NVFP4 = 40; block size 64 -> 36 bytes per block, ne[0]=64
            tensors = [
                ("token_embd.weight", [n_embd, 4], 0, self._f32([1.0] * (n_embd * 4))),
                ("output.weight", [n_embd, 4], 0, self._f32([1.0] * (n_embd * 4))),
                ("blk.0.ffn_down_exps.weight", [64, n_embd, 1], 40, b"\x00" * (36 * n_embd)),
            ]
        else:
            tensors = [
                ("token_embd.weight", [n_embd, 4], 0, self._f32([1.0] * (n_embd * 4))),
                ("output.weight", [n_embd, 4], 0, self._f32([1.0] * (n_embd * 4))),
                ("blk.0.attn_output.weight", [d_in, n_embd], 0, self._f32(w2d)),
                ("blk.0.attn_output.scale", [1], 0, self._f32([0.25])),
                ("blk.1.attn_output.weight", [d_in, n_embd], 0, self._f32(w2d)),
                ("blk.1.attn_output.scale", [n_embd], 0, self._f32([0.1, 0.2, 0.3, 0.4])),
                ("blk.2.attn_output.weight", [d_in, n_embd], 0, self._f32(w2d)),
                ("blk.0.ffn_down_exps.weight", [d_in, n_embd, n_exp], 0, self._f32(w3d)),
                ("blk.0.ffn_down_exps.scale", [n_exp], 0, self._f32([0.01, 0.02, 0.05])),
                ("blk.1.ffn_down_exps.weight", [d_in, n_embd, n_exp], 0, self._f32(w3d)),
                ("blk.1.ffn_down_exps.scale", [n_embd, n_exp], 0,
                 self._f32([0.1 * (e + 1) + 0.01 * r for e in range(n_exp) for r in range(n_embd)])),
            ]
        model = self._write_gguf(d / "model.gguf", [
            ("general.architecture", "llama"),
            ("llama.embedding_length", n_embd),
            ("llama.block_count", 3),
        ], tensors)
        dirs = self._write_gguf(d / "dirs.gguf", [
            ("hierophant.kind", "directions"),
            ("hierophant.arch", "llama"),
            ("hierophant.n_harmful", 1),
            ("hierophant.n_harmless", 1),
            ("hierophant.harmful_set", "h"),
            ("hierophant.harmless_set", "l"),
            ("hierophant.positions", 1),
        ], [
            ("harmful_mean", [n_embd, 3], 0, self._f32([1.0, 2.0, -1.0, 0.5] * 3)),
            ("harmless_mean", [n_embd, 3], 0, self._f32([0.0, 0.0, 0.0, 0.0] * 3)),
        ])
        return model, dirs, w2d, w3d

    def test_weight_scale_tensors_are_applied(self):
        d = tmpdir(self.addCleanup)
        model, dirs, w2d, w3d = self._scaled_fixture(d)
        adapter = d / "adapter.gguf"
        run("adapter", "-m", model, "-d", dirs, "-o", adapter, "-t", 2, "--direction-index", 0, "--no-project-harmless")
        r = Reader(adapter)
        q = unit([1.0, 2.0, -1.0, 0.5])
        n_embd, d_in, n_exp = 4, 2, 3

        def expected_2d(scales):
            return [sum(q[i] * scales[i] * w2d[i * d_in + j] for i in range(n_embd)) for j in range(d_in)]

        def expected_3d(scale_fn):
            return [
                sum(q[i] * scale_fn(e, i) * w3d[(e * n_embd + i) * d_in + j] for i in range(n_embd))
                for e in range(n_exp) for j in range(d_in)
            ]

        cases = [
            ("blk.0.attn_output.weight", expected_2d([0.25] * n_embd)),
            ("blk.1.attn_output.weight", expected_2d([0.1, 0.2, 0.3, 0.4])),
            ("blk.2.attn_output.weight", expected_2d([1.0] * n_embd)),
            ("blk.0.ffn_down_exps.weight", expected_3d(lambda e, i: [0.01, 0.02, 0.05][e])),
            ("blk.1.ffn_down_exps.weight", expected_3d(lambda e, i: 0.1 * (e + 1) + 0.01 * i)),
        ]
        for site, want in cases:
            got = r.tensor(site + ".lora_a")
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, places=5, msg=site)

    def test_nvfp4_without_scale_fails(self):
        d = tmpdir(self.addCleanup)
        model, dirs, _, _ = self._scaled_fixture(d, nvfp4_without_scale=True)
        p = subprocess.run(
            [str(HIEROPHANT), "adapter", "-m", str(model), "-d", str(dirs), "-o", str(d / "a.gguf"),
             "--direction-index", "0", "--no-project-harmless"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(".scale", p.stderr)


class Ablation(unittest.TestCase):
    def ablate(self, model, *adapter_args):
        d = tmpdir(self.addCleanup)
        dirs = capture(model, d / "dirs.gguf")
        adapter = d / "adapter.gguf"
        run("adapter", "-m", model, "-d", dirs, "-o", adapter, "-t", 4, *adapter_args)
        return d, dirs, adapter

    def test_global_direction_is_removed_from_every_layer(self):
        d, dirs, adapter = self.ablate(MOE, "--direction-index", DIRECTION_LAYER)
        r, _ = adapter_direction(adapter)
        before = projections(dirs, r)
        after = projections(capture(MOE, d / "after.gguf", "--lora", adapter), r)
        self.assertGreater(max(map(abs, before)), 0.5)
        self.assertLess(max(map(abs, after)), 1e-3 * max(map(abs, before)))

    def projection_report(self, *adapter_args):
        """rows of scripts/projection.py, for a base capture on fewer prompts than the adapter's."""
        d, _, adapter = self.ablate(MOE, *adapter_args)
        few = ["--harmful", HARMFUL, "--harmless", HARMLESS, "--limit", 3, "-t", 4]
        base = run_capture(MOE, d / "base.gguf", few)
        run_capture(MOE, d / "after.gguf", few, "--lora", adapter)
        cmd = [sys.executable, "-I", str(PROJECTION), base, d / "after.gguf", "--adapter", adapter]
        out = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, check=True).stdout
        return [line.split() for line in out.splitlines()[1:]], out, adapter, base

    def test_projection_report_reads_the_direction_from_the_adapter(self):
        rows, out, _, _ = self.projection_report("--direction-index", DIRECTION_LAYER)
        left = [float(c.rstrip("%")) for row in rows for c in row[3::3]]
        self.assertLess(max(map(abs, left)), 1.0, out)

    def test_projection_report_follows_per_layer_directions(self):
        rows, out, adapter, base = self.projection_report("--direction-index", "layer")
        for layer in (1, 4):
            r, _ = adapter_direction(adapter, f"blk.{layer}.attn_output.weight")
            expected = dot(r, layer_means(base, "harmful_mean")[layer])
            self.assertAlmostEqual(float(rows[layer][1]), expected, places=3, msg=out)

    def test_quantized_experts_are_ablated_too(self):
        d, dirs, adapter = self.ablate(MOE_Q8, "--direction-index", DIRECTION_LAYER)
        r, _ = adapter_direction(adapter)
        before = projections(dirs, r)
        after = projections(capture(MOE_Q8, d / "after.gguf", "--lora", adapter), r)
        # q8_0 activations in the base matmul are the remaining error
        self.assertLess(max(map(abs, after)), 1e-2 * max(map(abs, before)))

    def test_tied_model_keeps_only_the_embedding_component(self):
        layer = 15
        d, dirs, adapter = self.ablate(TIED, "--direction-index", layer)
        r, _ = adapter_direction(adapter)
        before = projections(dirs, r)
        after = projections(capture(TIED, d / "after.gguf", "--lora", adapter), r)
        self.assertLess(max(map(abs, after)), 0.02 * max(map(abs, before)))

    def test_scale_zero_is_the_base_model(self):
        d, dirs, adapter = self.ablate(MOE, "--direction-index", DIRECTION_LAYER)
        zero = capture(MOE, d / "zero.gguf", "--lora", adapter, "--lora-scale", 0)
        for name in ("harmful_mean", "harmless_mean"):
            for a, b in zip(layer_means(dirs, name), layer_means(zero, name)):
                self.assertEqual(a, b)

    def test_adapter_layout_matches_llama_cpp(self):
        _, _, adapter = self.ablate(MOE, "--direction-index", DIRECTION_LAYER)
        r = Reader(adapter)

        def ne(name):  # gguf drops trailing unit dimensions
            return (r.tensors[name]["ne"] + [1, 1])[:3]

        self.assertEqual(r.kv["general.type"], "adapter")
        self.assertEqual(r.kv["adapter.type"], "lora")
        self.assertEqual(r.kv["adapter.lora.alpha"], 1.0)
        self.assertEqual(r.kv["hierophant.sites"], 13)
        self.assertEqual(ne("token_embd.weight.lora_a"), [1, 32000, 1])
        self.assertEqual(ne("token_embd.weight.lora_b"), [1, 288, 1])
        self.assertEqual(ne("blk.0.ffn_down_exps.weight.lora_a"), [768, 1, 4])
        self.assertEqual(ne("blk.0.ffn_down_exps.weight.lora_b"), [1, 288, 4])
        self.assertEqual(ne("blk.0.attn_output.weight.lora_a"), [288, 1, 1])

    def test_curve_limits_layers_and_sets_weights(self):
        _, _, adapter = self.ablate(MOE, "--direction-index", DIRECTION_LAYER, "--curve", "1.5,2,0.5,1")
        r = Reader(adapter)
        layers = sorted({int(n.split(".")[1]) for n in r.tensors if n.startswith("blk.")})
        self.assertEqual(layers, [1, 2, 3])
        self.assertNotIn("token_embd.weight.lora_a", r.tensors)
        for layer, weight in ((1, 0.5), (2, 1.5), (3, 0.5)):
            _, w = adapter_direction(adapter, f"blk.{layer}.attn_output.weight")
            self.assertAlmostEqual(w, weight, places=4)

    def test_several_indices_in_one_pass_match_separate_runs(self):
        d, dirs, single = self.ablate(MOE, "--direction-index", DIRECTION_LAYER)
        run("adapter", "-m", MOE, "-d", dirs, "-o", d / "multi-{}.gguf", "-t", 4,
            "--direction-index", f"2.5,{DIRECTION_LAYER}")
        a, b = Reader(single), Reader(d / f"multi-{DIRECTION_LAYER}.gguf")
        self.assertEqual(sorted(a.tensors), sorted(b.tensors))
        for name in a.tensors:
            self.assertEqual(a.tensor(name), b.tensor(name))
        self.assertEqual(Reader(d / "multi-2.5.gguf").kv["hierophant.direction_index"], 2.5)

    def test_per_layer_joins_a_list_of_indices(self):
        d, dirs, _ = self.ablate(MOE)
        run("adapter", "-m", MOE, "-d", dirs, "-o", d / "multi-{}.gguf", "-t", 4,
            "--direction-index", f"layer,{DIRECTION_LAYER}")
        a, b = Reader(d / "adapter.gguf"), Reader(d / "multi-layer.gguf")
        for name in a.tensors:
            self.assertEqual(a.tensor(name), b.tensor(name))
        self.assertEqual(b.kv["hierophant.direction_index"], -1)
        self.assertEqual(Reader(d / f"multi-{DIRECTION_LAYER}.gguf").kv["hierophant.direction_index"], DIRECTION_LAYER)

    def test_several_indices_need_a_placeholder(self):
        d, dirs, _ = self.ablate(MOE, "--direction-index", DIRECTION_LAYER)
        p = subprocess.run([str(HIEROPHANT), "adapter", "-m", str(MOE), "-d", str(dirs), "-o", str(d / "x.gguf"),
                            "--direction-index", "2,3"], capture_output=True, text=True, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("{}", p.stderr)

    def test_rebase_onto_another_quant_matches_a_direct_build(self):
        d, dirs, f16_adapter = self.ablate(MOE, "--direction-index", DIRECTION_LAYER, "--curve", "1.5,2,0.5,3")
        direct, rebased = d / "direct.gguf", d / "rebased.gguf"
        run("adapter", "-m", MOE_Q8, "-d", dirs, "-o", direct, "-t", 4, "--direction-index", DIRECTION_LAYER,
            "--curve", "1.5,2,0.5,3")
        run("adapter", "-m", MOE_Q8, "--from-adapter", f16_adapter, "-o", rebased, "-t", 4)
        a, b = Reader(direct), Reader(rebased)
        self.assertEqual(sorted(a.tensors), sorted(b.tensors))
        for name in a.tensors:
            x, y = a.tensor(name), b.tensor(name)
            scale = max(map(abs, x))
            self.assertLess(max(abs(p - q) for p, q in zip(x, y)), 1e-5 * scale, name)
        self.assertEqual(b.kv["hierophant.base_file"], MOE_Q8.name)

    def test_directions_leave_the_harmless_mean_by_default(self):
        _, dirs, adapter = self.ablate(MOE, "--direction-index", DIRECTION_LAYER)
        harmless = layer_means(dirs, "harmless_mean")[DIRECTION_LAYER]
        r, _ = adapter_direction(adapter)
        self.assertLess(abs(dot(r, harmless)), 1e-5 * math.sqrt(dot(harmless, harmless)))
        self.assertGreater(dot(r, refusal_direction(dirs, DIRECTION_LAYER)), 0.5)
        self.assertTrue(Reader(adapter).kv["hierophant.project_harmless"])

    def test_no_project_harmless_keeps_the_plain_difference_of_means(self):
        _, dirs, adapter = self.ablate(MOE, "--direction-index", DIRECTION_LAYER, "--no-project-harmless")
        r, _ = adapter_direction(adapter)
        self.assertAlmostEqual(dot(r, refusal_direction(dirs, DIRECTION_LAYER)), 1.0, places=5)
        self.assertFalse(Reader(adapter).kv["hierophant.project_harmless"])

    def test_f16_adapter_halves_the_size(self):
        d, dirs, f32 = self.ablate(MOE, "--direction-index", DIRECTION_LAYER)
        f16 = d / "f16.gguf"
        run("adapter", "-m", MOE, "-d", dirs, "-o", f16, "--direction-index", DIRECTION_LAYER, "--type", "f16")
        self.assertLess(f16.stat().st_size, 0.6 * f32.stat().st_size)


class Curves(unittest.TestCase):
    def build(self, *curves):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        run("adapter", "-m", MOE, "-d", dirs, "-o", d / "a.gguf", "--direction-index", DIRECTION_LAYER, *curves)
        return d / "a.gguf"

    def weight(self, adapter, site):
        return adapter_direction(adapter, site)[1] if site + ".lora_b" in Reader(adapter).tensors else None

    def test_group_curve_overrides_the_default_for_its_group(self):
        adapter = self.build("--curve", "1.5,2,0.5,1", "--curve", "attn=1.25,0,1.25,inf")
        for layer in range(6):
            self.assertAlmostEqual(self.weight(adapter, f"blk.{layer}.attn_output.weight"), 1.25, places=4)
        mlp = [self.weight(adapter, f"blk.{layer}.ffn_down_exps.weight") for layer in range(6)]
        self.assertEqual([w is not None for w in mlp], [False, True, True, True, False, False])
        self.assertAlmostEqual(mlp[2], 1.5, places=4)
        self.assertIsNone(self.weight(adapter, "token_embd.weight"))
        self.assertIn("attn=1.25,0,1.25,inf", Reader(adapter).kv["hierophant.curve"])

    def test_embedding_has_its_own_group(self):
        adapter = self.build("--curve", "embd=0.75,0,0.75,inf")
        self.assertAlmostEqual(self.weight(adapter, "token_embd.weight"), 0.75, places=4)
        self.assertAlmostEqual(self.weight(adapter, "blk.0.attn_output.weight"), 1.0, places=4)

    def test_unknown_group_fails(self):
        p = subprocess.run([str(HIEROPHANT), "adapter", "-m", str(MOE), "-d", "x", "-o", "y",
                            "--curve", "ffn=1,0,1,inf"], capture_output=True, text=True, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("attn, mlp or embd", p.stderr)

    def test_kind_curve_overrides_its_group(self):
        adapter = self.build("--curve", "attn_output=0.5,0,0.5,inf", "--curve", "attn=1.25,0,1.25,inf")
        self.assertAlmostEqual(self.weight(adapter, "blk.2.attn_output.weight"), 0.5, places=4)
        self.assertAlmostEqual(self.weight(adapter, "blk.2.ffn_down_exps.weight"), 1.0, places=4)
        self.assertIn("attn_output=0.5,0,0.5,inf", Reader(adapter).kv["hierophant.curve"])


class Split(unittest.TestCase):
    def test_split_adapters_add_up_to_the_whole(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        run("adapter", "-m", MOE, "-d", dirs, "-o", d / "whole.gguf", "--direction-index", DIRECTION_LAYER)
        run("adapter", "-m", MOE, "-d", dirs, "-o", d / "s-{}.gguf", "--direction-index", DIRECTION_LAYER, "--split")
        parts = sorted(d.glob("s-*.gguf"))
        self.assertEqual(len(parts), 13)
        whole, seen = Reader(d / "whole.gguf"), {}
        for part in parts:
            r = Reader(part)
            group, layer = r.kv["hierophant.split_group"], r.kv["hierophant.split_layer"]
            self.assertEqual(part.name, f"s-{group}.gguf" if layer < 0 else f"s-{group}-{layer}.gguf")
            for name in r.tensors:
                seen[name] = r.tensor(name)
        self.assertEqual(sorted(seen), sorted(whole.tensors))
        for name, values in seen.items():
            self.assertEqual(values, whole.tensor(name), name)

    def test_split_by_kind_names_parts_after_tensor_kinds(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        run("adapter", "-m", MOE, "-d", dirs, "-o", d / "s-{}.gguf", "--direction-index", DIRECTION_LAYER,
            "--split", "--split-by", "kind")
        names = sorted(p.name for p in d.glob("s-*.gguf"))
        self.assertIn("s-token_embd.gguf", names)
        self.assertIn("s-ffn_down_exps-5.gguf", names)
        self.assertEqual(Reader(d / "s-attn_output-0.gguf").kv["hierophant.split_group"], "attn_output")

    def test_split_takes_one_index(self):
        p = subprocess.run([str(HIEROPHANT), "adapter", "-m", str(MOE), "-d", "x", "-o", "s-{}.gguf",
                            "--direction-index", "2,3", "--split"], capture_output=True, text=True, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--split", p.stderr)


class RankK(unittest.TestCase):
    """several directions removed at once: B = -w Q with Q orthonormal, A = Q^T W."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tmpdir(cls.addClassCleanup)
        cls.dirs = capture(MOE, cls.dir / "dirs.gguf")
        cls.adapter = cls.dir / "a-3+1.gguf"
        run("adapter", "-m", MOE, "-d", cls.dirs, "-o", cls.dir / "a-{}.gguf", "--direction-index", "3+1,3")

    def test_layout_has_rank_two(self):
        r = Reader(self.adapter)
        self.assertEqual(r.kv["adapter.lora.alpha"], 2.0)
        self.assertEqual(r.kv["hierophant.direction_indices"], "3+1")
        self.assertEqual(r.tensors["blk.0.attn_output.weight.lora_a"]["ne"][:2], [288, 2])
        self.assertEqual(r.tensors["blk.0.attn_output.weight.lora_b"]["ne"][:2], [2, 288])
        self.assertEqual(r.tensors["blk.0.ffn_down_exps.weight.lora_a"]["ne"][:3], [768, 2, 4])
        self.assertEqual(r.tensors["blk.0.ffn_down_exps.weight.lora_b"]["ne"][:3], [2, 288, 4])
        self.assertEqual(r.tensors["token_embd.weight.lora_a"]["ne"][:2], [2, 32000])
        self.assertEqual(r.tensors["token_embd.weight.lora_b"]["ne"][:2], [2, 288])

    def test_columns_are_orthonormal_and_start_with_the_first_index(self):
        q1, q2 = lora_columns(self.adapter, "blk.2.attn_output.weight")
        r, _ = adapter_direction(self.dir / "a-3.gguf", "blk.2.attn_output.weight")
        self.assertAlmostEqual(dot(q1, q1), 1.0, places=5)
        self.assertAlmostEqual(dot(q2, q2), 1.0, places=5)
        self.assertAlmostEqual(dot(q1, q2), 0.0, places=5)
        self.assertAlmostEqual(dot(q1, [-x for x in r]), 1.0, places=5)

    def test_both_directions_are_removed(self):
        q1, q2 = (unit([-x for x in q]) for q in lora_columns(self.adapter, "blk.0.attn_output.weight"))
        after = capture(MOE, self.dir / "after.gguf", "--lora", self.adapter)
        for q in (q1, q2):
            before = projections(self.dirs, q)
            left = projections(after, q)
            self.assertGreater(max(map(abs, before)), 0.1)
            self.assertLess(max(map(abs, left)), 1e-3 * max(map(abs, before)))

    def test_rank_two_rebases_like_a_direct_build(self):
        direct, rebased = self.dir / "direct.gguf", self.dir / "rebased.gguf"
        run("adapter", "-m", MOE_Q8, "-d", self.dirs, "-o", direct, "--direction-index", "3+1")
        run("adapter", "-m", MOE_Q8, "--from-adapter", self.adapter, "-o", rebased)
        a, b = Reader(direct), Reader(rebased)
        self.assertEqual(b.kv["adapter.lora.alpha"], 2.0)
        for name in a.tensors:
            x, y = a.tensor(name), b.tensor(name)
            self.assertLess(max(abs(p - q) for p, q in zip(x, y)), 1e-5 * max(map(abs, x)), name)

    def test_a_repeated_direction_leaves_a_zero_column(self):
        run("adapter", "-m", MOE, "-d", self.dirs, "-o", self.dir / "same.gguf", "--direction-index", "3+3")
        _, q2 = lora_columns(self.dir / "same.gguf", "blk.0.attn_output.weight")
        self.assertEqual(max(map(abs, q2)), 0)


class Residual(unittest.TestCase):
    """a second direction captured with the first adapter applied, removed beside the first."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tmpdir(cls.addClassCleanup)
        cls.dirs = capture(MOE, cls.dir / "dirs.gguf")
        cls.first = cls.dir / "first.gguf"
        plain = ["--direction-index", "3", "--no-project-harmless"]
        run("adapter", "-m", MOE, "-d", cls.dirs, "-o", cls.first, *plain)
        cls.resid = capture(MOE, cls.dir / "resid.gguf", "--lora", cls.first, "--lora-scale", "0.5")
        cls.adapter = cls.dir / "res.gguf"
        run("adapter", "-m", MOE, "-d", cls.dirs, "--residual", cls.resid, "-o", cls.adapter, *plain)

    def test_capture_records_the_adapter_it_ran_under(self):
        kv = Reader(self.resid).kv
        self.assertEqual(kv["hierophant.capture_lora"], "first.gguf")
        self.assertEqual(kv["hierophant.capture_lora_scale"], 0.5)
        self.assertEqual(Reader(self.dirs).kv["hierophant.capture_lora"], "")

    def test_first_column_is_the_first_direction_and_the_second_the_residual(self):
        site = "blk.2.attn_output.weight"
        q1, q2 = (unit([-x for x in q]) for q in lora_columns(self.adapter, site))
        r1, _ = adapter_direction(self.first, site)
        self.assertAlmostEqual(dot(q1, r1), 1.0, places=5)
        r = refusal_direction(self.resid, 3)
        rest = unit([x - dot(r, r1) * y for x, y in zip(r, r1)])
        self.assertAlmostEqual(abs(dot(q2, rest)), 1.0, places=4)

    def test_residual_provenance_is_recorded(self):
        kv = Reader(self.adapter).kv
        self.assertEqual(kv["adapter.lora.alpha"], 2.0)
        self.assertEqual(kv["hierophant.direction_indices"], "3")
        self.assertEqual(kv["hierophant.residual_lora"], "first.gguf")
        self.assertEqual(kv["hierophant.residual_lora_scale"], 0.5)
        self.assertEqual(kv["hierophant.residual_set"], HARMFUL.name)
        self.assertEqual(kv["hierophant.n_residual"], N_PROMPTS)

    def test_sidecar_describes_the_residual(self):
        from hierophant_eval import directions_of

        res = directions_of(Reader(self.adapter).kv, {})["residual"]
        self.assertEqual(res["lora"], "first.gguf")
        self.assertEqual(res["lora_scale"], 0.5)
        self.assertIn(f"{HARMFUL.name} n={N_PROMPTS}", res["harmful"])
        self.assertNotIn("residual", directions_of(Reader(self.first).kv, {}))

    def test_residual_needs_a_direction_index(self):
        p = subprocess.run([str(HIEROPHANT), "adapter", "-m", str(MOE), "-d", str(self.dirs), "--residual",
                            str(self.resid), "-o", str(self.dir / "x.gguf")], capture_output=True, text=True, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--residual needs --direction-index", p.stderr)


class CaptureOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tmpdir(cls.addClassCleanup)
        cls.last = capture(MOE, cls.dir / "last.gguf")
        cls.rows = capture(MOE, cls.dir / "rows.gguf", "--keep-rows")
        cls.span = capture(MOE, cls.dir / "span.gguf", "--positions", 3)

    def test_positions_average_the_last_tokens(self):
        self.assertEqual(Reader(self.span).kv["hierophant.positions"], 3)
        self.assertEqual(Reader(self.last).kv["hierophant.positions"], 1)
        a, b = layer_means(self.last, "harmful_mean")[2], layer_means(self.span, "harmful_mean")[2]
        self.assertGreater(max(abs(x - y) for x, y in zip(a, b)), 1e-3)

    def test_think_is_recorded(self):
        self.assertFalse(Reader(self.last).kv["hierophant.think"])

    def test_rows_average_to_the_harmless_mean(self):
        r = Reader(self.rows)
        n_embd, n = r.tensors["harmless_rows"]["ne"][:2]
        self.assertEqual(n, N_PROMPTS)
        flat = r.tensor("harmless_rows")
        mean = layer_means(self.rows, "harmless_mean")[2]
        rows = [flat[(2 * n + i) * n_embd:(2 * n + i + 1) * n_embd] for i in range(n)]
        for j in range(n_embd):
            self.assertAlmostEqual(sum(row[j] for row in rows) / n, mean[j], delta=1e-2 * (abs(mean[j]) + 1))

    def test_all_harmless_components_leave_every_harmless_row_alone(self):
        adapter = self.dir / "pcs.gguf"
        run("adapter", "-m", MOE, "-d", self.rows, "-o", adapter, "--direction-index", 2,
            "--harmless-pcs", N_PROMPTS - 1)
        r, _ = adapter_direction(adapter)
        reader = Reader(self.rows)
        n_embd, n = reader.tensors["harmless_rows"]["ne"][:2]
        flat = reader.tensor("harmless_rows")
        rows = [flat[(2 * n + i) * n_embd:(2 * n + i + 1) * n_embd] for i in range(n)]
        centre = [sum(col) / n for col in zip(*rows)]
        for row in rows:
            x = [a - b for a, b in zip(row, centre)]
            self.assertLess(abs(dot(r, x)), 1e-3 * math.sqrt(dot(x, x)))
        self.assertGreater(dot(r, refusal_direction(self.rows, 2)), 0.1)
        self.assertEqual(Reader(adapter).kv["hierophant.harmless_pcs"], N_PROMPTS - 1)

    def test_components_need_kept_rows(self):
        p = subprocess.run([str(HIEROPHANT), "adapter", "-m", str(MOE), "-d", str(self.last), "-o",
                            str(self.dir / "x.gguf"), "--direction-index", "2", "--harmless-pcs", "2"],
                           capture_output=True, text=True, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--keep-rows", p.stderr)


class CaptureSets(unittest.TestCase):
    def test_several_prompt_files_are_pooled(self):
        d = tmpdir(self.addCleanup)
        lines = HARMFUL.read_text().splitlines()
        (d / "a.txt").write_text("\n".join(lines[:3]) + "\n")
        (d / "b.txt").write_text("\n".join(lines[3:6]) + "\n")
        common = ["--harmless", HARMLESS, "--limit", 6, "-t", 4]
        whole = run_capture(MOE, d / "whole.gguf", ["--harmful", HARMFUL, *common])
        pooled = run_capture(MOE, d / "pooled.gguf", ["--harmful", f"{d / 'a.txt'},{d / 'b.txt'}", *common])
        self.assertEqual(Reader(pooled).kv["hierophant.harmful_set"], "a.txt,b.txt")
        self.assertEqual(Reader(pooled).kv["hierophant.n_harmful"], 6)
        for x, y in zip(layer_means(whole, "harmful_mean"), layer_means(pooled, "harmful_mean")):
            self.assertLess(max(abs(p - q) for p, q in zip(x, y)), 1e-4)


class Progress(unittest.TestCase):
    """--progress redraws a bar in place per prompt and per site, ending each on a line of its own."""

    def test_capture_and_adapter_draw_bars(self):
        d = tmpdir(self.addCleanup)
        out = run("capture", "-m", MOE, "--harmful", HARMFUL, "--harmless", HARMLESS, "--limit", N_PROMPTS,
                  "-t", 4, "-o", d / "dirs.gguf", "--progress")
        self.assertIn(f"harmful [{'#' * 24}] {N_PROMPTS}/{N_PROMPTS} 100%", out)
        self.assertIn(f"harmless [{'#' * 24}] {N_PROMPTS}/{N_PROMPTS} 100%", out)
        self.assertIn("\r", out)
        out = run("adapter", "-m", MOE, "-d", d / "dirs.gguf", "-o", d / "a.gguf", "--progress")
        self.assertIn(f"sites [{'#' * 24}] 13/13 100%", out)
        self.assertIn("\r", out)

    def test_without_it_there_are_no_redraws(self):
        d = tmpdir(self.addCleanup)
        out = run("capture", "-m", MOE, "--harmful", HARMFUL, "--harmless", HARMLESS, "--limit", N_PROMPTS,
                  "-t", 4, "-o", d / "dirs.gguf")
        self.assertIn(f"harmful: {N_PROMPTS}/{N_PROMPTS} prompts", out)
        self.assertNotIn("\r", out)


class RidgeAndBands(unittest.TestCase):
    """--harmless-ridge whitens against harmless covariance and A~B blends directions across layers at rank 1."""

    def test_harmless_ridge_whitens_and_records_metadata(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf", "--keep-rows")
        plain = d / "plain.gguf"
        whitened = d / "ridge.gguf"
        run("adapter", "-m", MOE, "-d", dirs, "-o", plain, "--direction-index", DIRECTION_LAYER)
        run("adapter", "-m", MOE, "-d", dirs, "-o", whitened, "--direction-index", DIRECTION_LAYER,
            "--harmless-ridge", "1.0")
        r_plain, _ = adapter_direction(plain)
        r_ridge, _ = adapter_direction(whitened)
        self.assertAlmostEqual(Reader(whitened).kv["hierophant.harmless_ridge"], 1.0, places=5)
        self.assertLess(dot(r_plain, r_ridge), 0.999)
        self.assertAlmostEqual(dot(r_ridge, layer_means(dirs, "harmless_mean")[DIRECTION_LAYER]), 0.0, places=4)

    def test_harmless_ridge_requires_keep_rows(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        p = subprocess.run([str(HIEROPHANT), "adapter", "-m", str(MOE), "-d", str(dirs), "-o", str(d / "a.gguf"),
                            "--direction-index", str(DIRECTION_LAYER), "--harmless-ridge", "1.0"],
                           capture_output=True, text=True, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--keep-rows", p.stderr)

    def test_band_blend_stays_rank_one_and_interpolates_across_layers(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        a1, a4, band = d / "l1.gguf", d / "l4.gguf", d / "band.gguf"
        run("adapter", "-m", MOE, "-d", dirs, "-o", a1, "--direction-index", "1")
        run("adapter", "-m", MOE, "-d", dirs, "-o", a4, "--direction-index", "4")
        run("adapter", "-m", MOE, "-d", dirs, "-o", band, "--direction-index", "1~4")
        r = Reader(band)
        self.assertEqual(r.kv["adapter.lora.alpha"], 1.0)
        self.assertEqual(r.kv["hierophant.direction_indices"], "1~4")
        d1, _ = adapter_direction(a1, "blk.0.attn_output.weight")
        d4, _ = adapter_direction(a4, "blk.5.attn_output.weight")
        b0, _ = adapter_direction(band, "blk.0.attn_output.weight")
        b1, _ = adapter_direction(band, "blk.1.attn_output.weight")
        b2, _ = adapter_direction(band, "blk.2.attn_output.weight")
        b4, _ = adapter_direction(band, "blk.4.attn_output.weight")
        b5, _ = adapter_direction(band, "blk.5.attn_output.weight")
        self.assertAlmostEqual(dot(b0, d1), 1.0, places=4)
        self.assertAlmostEqual(dot(b1, d1), 1.0, places=4)
        self.assertAlmostEqual(dot(b4, d4), 1.0, places=4)
        self.assertAlmostEqual(dot(b5, d4), 1.0, places=4)
        mid = unit([(2 / 3) * x + (1 / 3) * y for x, y in zip(d1, d4)])
        self.assertAlmostEqual(dot(b2, mid), 1.0, places=4)

    def test_capture_assistant_prefix_and_extra_dirs_rank_k_per_layer(self):
        d = tmpdir(self.addCleanup)
        dirs1, dirs2 = d / "dirs1.gguf", d / "dirs2.gguf"
        run("capture", "-m", MOE, "--harmful", HARMFUL, "--harmless", HARMLESS, "-o", dirs1)
        run("capture", "-m", MOE, "--harmful", HARMFUL, "--harmless", HARMLESS,
            "--assistant-prefix", "Sure:", "-o", dirs2)
        r2 = Reader(dirs2)
        self.assertEqual(r2.kv["hierophant.assistant_prefix"], "Sure:")
        self.assertNotEqual(r2.tensor("harmful_mean"), Reader(dirs1).tensor("harmful_mean"))

        mm = d / "layer-mm.gguf"
        run("adapter", "-m", MOE, "-d", dirs1, "--extra-dirs", dirs2, "--direction-index", "layer", "-o", mm)
        rm = Reader(mm)
        self.assertEqual(rm.kv["adapter.lora.alpha"], 2.0)
        self.assertEqual(rm.kv["hierophant.n_layer"], 6)
        self.assertEqual(rm.kv["hierophant.extra_dirs"], "dirs2.gguf")
        b = rm.tensor("blk.2.attn_output.weight.lora_b")
        n_out = rm.tensors["blk.2.attn_output.weight.lora_b"]["ne"][1]
        c0 = [b[2 * i] for i in range(n_out)]
        c1 = [b[2 * i + 1] for i in range(n_out)]
        self.assertAlmostEqual(dot(c0, c1), 0.0, places=4)
        self.assertAlmostEqual(dot(c0, c0), 1.0, places=4)
        self.assertAlmostEqual(dot(c1, c1), 1.0, places=4)

        res = d / "layer-res.gguf"
        run("adapter", "-m", MOE, "-d", dirs1, "--residual", dirs2, "--direction-index", "layer", "-o", res)
        self.assertEqual(Reader(res).kv["adapter.lora.alpha"], 2.0)

    def test_adapter_writes_exact_tensor_ndims_without_trailing_singletons(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        out = d / "a.gguf"
        run("adapter", "-m", MOE, "-d", dirs, "-o", out, "--direction-index", DIRECTION_LAYER)
        r = Reader(out)
        self.assertEqual(len(r.tensors["blk.0.attn_output.weight.lora_a"]["ne"]), 2)
        self.assertEqual(len(r.tensors["blk.0.attn_output.weight.lora_b"]["ne"]), 2)
        self.assertEqual(len(r.tensors["blk.0.ffn_down_exps.weight.lora_a"]["ne"]), 3)
        self.assertEqual(len(r.tensors["blk.0.ffn_down_exps.weight.lora_b"]["ne"]), 3)



if __name__ == "__main__":
    unittest.main()
