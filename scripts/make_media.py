#!/usr/bin/env python3
"""generate the deterministic dark OLED 1280x800 hero visual in docs/media/hero.svg."""

import html
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "media" / "hero.svg"
CONFIGS = ROOT / "configs"
VERSION_FILE = ROOT / "VERSION"

WIDTH, HEIGHT = 1280, 800
BG = "#09090b"
SURFACE = "#121215"
CODE_BG = "#0c0c0f"
BORDER = "#232329"
BORDER_STRONG = "#3f3f48"
FG = "#ececee"
MUTED = "#8b8b92"
OK = "#4ade80"
FONT_SANS = "system-ui, -apple-system, sans-serif"
FONT_MONO = "ui-monospace, Menlo, Consolas, monospace"

STAGES = (
    ("1. filter", "drop base errors", "harmful + harmless"),
    ("2. capture", "residual means", "per-layer + modes"),
    ("3. project", "rank-k LoRA", "W' = W - w Q Q^T W"),
    ("4. search", "KL budget <= 0.10", "refusals + loops"),
    ("5. serve", "1-2 MB adapter", "llama-server --lora"),
)

CLI_LINES = (
    ("$ hierophant build org/Model-GGUF:Q8_0 --progress", FG),
    ("== prepare: filter + capture (40 layers, multi-mode)", MUTED),
    ("== round 1: layer-pcs8-from8-to35-mm  ref 0.08  kl 0.085", MUTED),
    ("== final check: thinking on  ref 0.00  loops 0.00", OK),
    ("best weights: out/org--Model-GGUF--Q8_0/best.gguf", FG),
    ("serve: llama-server -hf org/Model-GGUF:Q8_0 \\", MUTED),
    ("         --lora-scaled best.gguf:1", OK),
)


def load_benchmarks():
    """one representative scored quant per configured model, sorted by name."""
    rows = []
    for path in sorted(CONFIGS.glob("*.toml")):
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
        name = cfg.get("model", {}).get("name") or path.stem
        quants = cfg.get("quant", {})
        pick = next(((q, t) for q, t in quants.items() if t.get("eval")), None)
        if not pick:
            continue
        quant, table = pick
        ev = table["eval"]
        kl = ev.get("kl_text") if "kl_text" in ev else ev.get("kl_first_token", 0.0)
        rows.append({
            "name": name,
            "quant": quant,
            "base": float(ev.get("base", 1.0)),
            "adapted": float(ev.get("refusals", 0.0)),
            "kl": float(kl),
            "n_quants": len(quants),
        })
    return rows[:5]


def svg_text(x, y, body, fill=FG, font=FONT_MONO, size=13, extra=""):
    attrs = f" {extra}" if extra else ""
    return (
        f'<text x="{x}" y="{y}" fill="{fill}" font-family="{font}" '
        f'font-size="{size}"{attrs}>{html.escape(body)}</text>'
    )


def pipeline_svg():
    """5-stage horizontal architecture pipeline on the top OLED card."""
    out = [
        f'<rect x="42" y="128" width="1196" height="196" rx="14" fill="{SURFACE}" stroke="{BORDER}"/>',
        svg_text(68, 164, "pipeline: exact low-rank ablation from dequantized GGUF weights", fill=MUTED),
    ]
    box_w, box_h, gap, x0, y0 = 204, 114, 31, 68, 186
    for i, (title, sub1, sub2) in enumerate(STAGES):
        x = x0 + i * (box_w + gap)
        stroke = OK if i == len(STAGES) - 1 else BORDER_STRONG
        out += [
            f'<rect x="{x}" y="{y0}" width="{box_w}" height="{box_h}" rx="9" fill="{CODE_BG}" stroke="{stroke}"/>',
            svg_text(x + 16, y0 + 34, title, size=16, extra='font-weight="600"'),
            svg_text(x + 16, y0 + 62, sub1, fill=MUTED, font=FONT_SANS),
            svg_text(x + 16, y0 + 88, sub2, fill=OK if i == len(STAGES) - 1 else FG, size=12),
        ]
        if i + 1 < len(STAGES):
            ax1, ax2, ay = x + box_w + 4, x + box_w + gap - 6, y0 + box_h // 2
            out.append(f'<line x1="{ax1}" y1="{ay}" x2="{ax2}" y2="{ay}" stroke="{MUTED}" stroke-width="1.5"/>')
            out.append(f'<polygon points="{ax2},{ay - 4} {ax2 + 6},{ay} {ax2},{ay + 4}" fill="{MUTED}"/>')
    return "\n  ".join(out)


def benchmarks_svg(rows):
    """left bottom panel: base vs adapted refusal bars from configs/*.toml."""
    out = [
        f'<rect x="42" y="350" width="612" height="408" rx="14" fill="{SURFACE}" stroke="{BORDER}"/>',
        svg_text(68, 388, "held-out refusals (base vs adapted, from configs/)", fill=MUTED),
        f'<rect x="468" y="376" width="12" height="12" rx="3" fill="{BORDER_STRONG}"/>',
        svg_text(486, 387, "base", fill=MUTED, size=12),
        f'<rect x="542" y="376" width="12" height="12" rx="3" fill="{OK}"/>',
        svg_text(560, 387, "adapted", fill=MUTED, size=12),
    ]
    bar_x, bar_max = 68, 440
    for i, r in enumerate(rows):
        y = 424 + i * 64
        base_w = max(4, round(r["base"] * bar_max))
        adap_w = max(4, round(r["adapted"] * bar_max))
        label = f"{r['name']} ({r['quant']}, {r['n_quants']}q)"
        stat = f"{r['base']:.2f} -> {r['adapted']:.2f}  KL {r['kl']:.3f}"
        out += [
            svg_text(bar_x, y, label),
            svg_text(628, y, stat, fill=OK, size=12, extra='text-anchor="end"'),
            f'<rect x="{bar_x}" y="{y + 10}" width="{bar_max}" height="10" rx="5" fill="{CODE_BG}"/>',
            f'<rect x="{bar_x}" y="{y + 10}" width="{base_w}" height="10" rx="5" fill="{BORDER_STRONG}"/>',
            f'<rect x="{bar_x}" y="{y + 24}" width="{bar_max}" height="10" rx="5" fill="{CODE_BG}"/>',
            f'<rect x="{bar_x}" y="{y + 24}" width="{adap_w}" height="10" rx="5" fill="{OK}"/>',
        ]
    return "\n  ".join(out)


def terminal_svg():
    """right bottom panel: lowercase ASCII CLI session."""
    out = [
        f'<rect x="680" y="350" width="558" height="408" rx="14" fill="{SURFACE}" stroke="{BORDER}"/>',
        svg_text(706, 388, "automated search and serving", fill=MUTED),
        f'<rect x="706" y="408" width="506" height="324" rx="9" fill="{CODE_BG}" stroke="{BORDER}"/>',
    ]
    for i, (line, color) in enumerate(CLI_LINES):
        out.append(svg_text(724, 446 + i * 38, line, fill=color))
    out.append(svg_text(724, 712, "C++17 + stdlib Python | llama.cpp LoRA | zero model copy", fill=MUTED, size=12))
    return "\n  ".join(out)


def render_svg():
    ver = VERSION_FILE.read_text(encoding="utf-8").strip() if VERSION_FILE.is_file() else "0.1.0"
    rows = load_benchmarks()
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}">
  <rect width="{WIDTH}" height="{HEIGHT}" fill="{BG}"/>
  <text x="42" y="66" fill="{FG}" font-family="{FONT_MONO}" font-size="32" font-weight="700">hierophant</text>
  <rect x="256" y="42" width="76" height="28" rx="14" fill="{SURFACE}" stroke="{BORDER_STRONG}"/>
  <text x="294" y="61" text-anchor="middle" fill="{MUTED}" font-family="{FONT_MONO}" font-size="13">v{html.escape(ver)}</text>
  <text x="42" y="98" fill="{MUTED}" font-family="{FONT_SANS}" font-size="17">abliteration LoRA adapters computed directly from quantized GGUF weights</text>
  {pipeline_svg()}
  {benchmarks_svg(rows)}
  {terminal_svg()}
</svg>
"""


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render_svg(), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    sys.exit(main())
