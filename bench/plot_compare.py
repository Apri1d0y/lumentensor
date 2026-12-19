"""Render two existing comparison reports using only the Python standard library."""

import argparse
import json
import math
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
METRICS = (
    ("output_token_s", "端到端输出吞吐量", "tok/s", 1, "越高越好"),
    ("ttft_ms", "首 token 延迟", "ms", 2, "越低越好"),
    ("tpot_ms", "后续 token 平均间隔", "ms", 2, "越低越好"),
)
COLORS = ("#135EC7", "#B94C11")


def paired_reports(folder):
    reports, cases = [], []
    for engine in ("lumentensor", "vllm"):
        path = folder / f"compare-{engine}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["args"]["engine"] != engine:
            raise ValueError(f"unexpected engine in {path}")
        rows = {r["name"]: r for r in report["cases"]}
        if not rows or len(rows) != len(report["cases"]):
            raise ValueError(f"empty or duplicate cases in {path}")
        reports.append(report)
        cases.append(rows)

    left, right = reports
    for key in ("model", "dtype", "max_seqs", "prefix", "temperature", "top_p", "top_k",
                "warmup", "repeats"):
        if left["args"][key] != right["args"][key]:
            raise ValueError(f"unmatched benchmark setting: {key}")
    if cases[0].keys() != cases[1].keys():
        raise ValueError("the two reports must cover the same cases")
    pairs = []
    for name, lt in cases[0].items():
        vllm = cases[1][name]
        if lt["workload"] != vllm["workload"]:
            raise ValueError(f"unmatched workload: {name}")
        pairs.append((lt, vllm))
    return reports, pairs


def scale(maximum):
    base = 10 ** math.floor(math.log10(maximum / 4))
    step = next(x * base for x in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if x * base >= maximum / 5)
    count = math.ceil(maximum / step)
    return [i * step for i in range(count + 1)]


def symbol(series, x, y):
    if series == 0:
        return f'<circle cx="{x}" cy="{y}" r="5.5" fill="{COLORS[0]}"/>'
    return f'<path d="M{x} {y}m0 -7 7 7 -7 7 -7 -7Z" fill="{COLORS[1]}"/>'


def chart(pairs, args, metric, compact=False):
    key, title, unit, digits, direction = metric
    values = [[r["summary"][key]["p50"] for r in pair] for pair in pairs]
    ticks = scale(max(max(v) for v in values))
    n = len(pairs)
    width = max(400, 64 + 84 * n) if compact else max(960, 100 + 190 * n)
    left, right = (48, width - 6) if compact else (80, width - 32)
    top, bottom = (126, 352) if compact else (124, 428)
    height = bottom + (62 if compact else 90)
    xs = [round(left + (right - left) * (i + 0.5) / n, 1) for i in range(n)]

    def y(value):
        return round(bottom - value / ticks[-1] * (bottom - top), 2)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="LumenTensor 与官方 vLLM 的{title}">',
        f'<title>{title} · {unit} · {direction}</title>',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<g font-family="Inter, Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
        'style="font-variant-numeric:tabular-nums" fill="#18263A">',
    ]

    def text(x, y, label, size=14, color="#526176", anchor="middle", weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{escape(str(label))}</text>')

    pad = 15 if compact else 32
    text(pad, 31 if compact else 41, title, 19 if compact else 26, "#18263A", "start", 700)
    dtype = {"float16": "FP16", "bfloat16": "BF16"}.get(args["dtype"], args["dtype"])
    subtitle = f'{Path(args["model"]).name}  ·  {dtype}  ·  {unit}  ·  中位数  ·  {direction}'
    text(pad, 55 if compact else 70, subtitle, 12 if compact else 15, anchor="start")
    for s, label in enumerate(("LumenTensor", "官方 vLLM")):
        x0, y0 = (pad + s * 162, 84) if compact else (width - 338 + 170 * s, 51)
        dash = ' stroke-dasharray="7 5"' if s else ''
        svg.append(f'<path d="M{x0} {y0}h36" stroke="{COLORS[s]}" stroke-width="3"{dash}/>')
        svg.append(symbol(s, x0 + 18, y0))
        text(x0 + 44, y0 + 5, label, 13 if compact else 16, COLORS[s], "start", 600)

    for tick in ticks:
        pos = y(tick)
        svg.append(f'<path d="M{left} {pos}H{right}" stroke="#DCE3EC" stroke-width="1"/>')
        text(left - 9, pos + 4, f"{tick:,g}", 11 if compact else 14, anchor="end")
    for s in (1, 0):
        points = " ".join(f"{x},{y(v[s])}" for x, v in zip(xs, values))
        dash = ' stroke-dasharray="8 5"' if s else ""
        svg.append(f'<polyline points="{points}" fill="none" stroke="{COLORS[s]}" '
                   f'stroke-width="{2.4 if compact else 3.3}" stroke-linejoin="round"{dash}/>')
        for x, v in zip(xs, values):
            svg.append(symbol(s, x, y(v[s])))
    for i, ((row, _), x, v) in enumerate(zip(pairs, xs, values)):
        text(x, bottom + 44, row["name"], 11 if compact else 16, "#223650", weight=600)
        batch, length, count, mixed, _ = row["workload"]
        if not compact:
            detail = f"{batch} 条  ·  {length} → {count}" if not mixed else f"{batch} 条短请求 + {batch} 条长请求"
            text(x, bottom + 69, detail)
        upper = 0 if v[0] >= v[1] else 1
        for s in range(2):
            above = s == upper
            label = f"{v[s]:,.{digits}f}"
            ty = y(v[s]) + ((-12 if above else 20) if compact else (-15 if above else 26))
            size = 11.5 if compact else 16
            # Keep labels outside rising segments and inside the gap at a peak.
            def toward_label(j):
                return 0 <= j < n and (y(values[j][s]) - y(v[s])) * (-1 if above else 1) > 20

            before, after = toward_label(i - 1), toward_label(i + 1)
            dx = (before - after) * (15 if compact else 28)
            if before and after:
                ty += -26 if above else 26
                dx = math.copysign(7, y(values[i + 1][s]) - y(values[i - 1][s]))
                if not above:
                    dx = -dx
            text(x + dx, ty, label, size, COLORS[s], weight=650)
    svg.append("</g></svg>")
    return "\n".join(svg)


def page(reports, pairs, figures):
    lt, official = reports
    a = lt["args"]
    controls, panels = [], []
    for i, (_, label, _, _, _) in enumerate(METRICS):
        checked = " checked" if i == 0 else ""
        controls.append(f'<label><input type="radio" name="metric"{checked}><span>{label}</span></label>')
        panels.append(f'<section data-index="{i}"><div class="large">{figures[i]}</div>'
                      f'<div class="small">{chart(pairs, a, METRICS[i], True)}</div></section>')

    unstable = [f'{engine} 的 {escape(row["name"])}' for pair in pairs
                for engine, row in zip(("LumenTensor", "vLLM"), pair) if not row["summary"]["output_stable"]]
    note = "、".join(unstable) + " 在重复测量中输出哈希有变化。" if unstable else ""
    css = """
    *{box-sizing:border-box}body{margin:0;background:#f2f5f9;color:#18263a;font:15px/1.6
    system-ui,"Microsoft YaHei",sans-serif}main{max-width:1056px;margin:auto;padding:32px 24px}
    h1{margin:0;font-size:clamp(21px,3vw,29px)}p{margin:7px 0 15px;color:#4e5e73;font-size:14px}
    article{background:white;border:1px solid #dce3ec;border-radius:16px;overflow:hidden}
    fieldset{display:flex;flex-wrap:wrap;gap:6px;border:0;border-bottom:1px solid #e3eaf0;margin:0;padding:14px 20px}
    label{position:relative}input{position:absolute;opacity:0}span{display:block;padding:9px 13px;
    border-radius:8px;font-weight:600;cursor:pointer;color:#41556c}input:checked+span{background:#e7f0fe;color:#134ba5}
    input:focus-visible+span{outline:2px solid currentColor}section{display:none;overflow-x:auto}
    section:first-of-type{display:block}
    article:has(input:checked) section{display:none}
    article:has(label:nth-child(1) input:checked) section[data-index="0"],
    article:has(label:nth-child(2) input:checked) section[data-index="1"],
    article:has(label:nth-child(3) input:checked) section[data-index="2"]{display:block}
    svg{display:block;width:100%;height:auto}.small{display:none}
    footer{padding:12px 4px}footer p{margin:4px 0} @media(max-width:680px){
    main{padding:16px 8px}fieldset{padding:8px;gap:2px}span{font-size:13px;padding:10px 7px}
    .large{display:none}.small{display:block}p{font-size:13px}}
    """
    if len(pairs) > 4:
        css += f".large svg{{min-width:{155 * len(pairs)}px}}.small svg{{min-width:{90 * len(pairs)}px}}"
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LumenTensor 与 vLLM 性能对比</title><style>{css}</style>
<main><h1>LumenTensor 与官方 vLLM</h1>
<p>{escape(lt["environment"]["gpu"])} · 预热 {a["warmup"]} 轮 · 测量 {a["repeats"]} 轮 · 含预填充</p>
<article><fieldset aria-label="对比指标">{''.join(controls)}</fieldset>{''.join(panels)}</article>
<footer><p>横轴是独立请求场景。吞吐量按轮次取中位数，延迟按请求取中位数。</p>
<p>LumenTensor 使用 PyTorch {escape(lt["packages"]["torch"])}，官方 vLLM {escape(official["packages"]["vllm"])}
使用 PyTorch {escape(official["packages"]["torch"])}。{note}</p></footer></main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=OUT, type=Path, help="directory containing both comparison JSONs")
    args = parser.parse_args()
    try:
        reports, pairs = paired_reports(args.dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    figures = [chart(pairs, reports[0]["args"], metric) for metric in METRICS]
    for suffix, content in (("svg", figures[0]), ("html", page(reports, pairs, figures))):
        path = args.dir / ("comparison." + suffix)
        path.write_text(content, encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
