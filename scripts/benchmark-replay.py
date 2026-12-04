#!/usr/bin/env python3
"""
ZeroHourReloaded — Giant Battle Replay Benchmark Runner & Report Generator

Usage:
  python scripts/benchmark-replay.py run [--suite quick|full|logic|render] [--res 1920x1080] [--camera fixed|orbit|both]
  python scripts/benchmark-replay.py record --out benchmarks/replays/twilight_flame_giant_battle.rep [--frames 15000]
  python scripts/benchmark-replay.py discover --replay <path.rep> [--window 450]
  python scripts/benchmark-replay.py verify-parity [--manifest benchmarks/replays/twilight_flame_giant_battle.manifest.json]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "Benchmarks" / "replays" / "twilight_flame_giant_battle.manifest.json"
DEFAULT_GAME_DIR = Path(r"E:\Development\UberGenerals\GeneralsZeroHour-TSH")
DEFAULT_EXE = DEFAULT_GAME_DIR / "generalszh-vulkan64.exe"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "Benchmarks" / "results"


RENDER_PRESETS: dict[str, dict[str, str]] = {
    "classic": {
        "ZHR_GRAPHICS_MODE": "classic",
        "ZHR_MSAA": "1",
        "ZHR_SMAA": "0",
        "ZHR_MESH_SMOOTHING": "0",
    },
    "remastered_base": {
        "ZHR_GRAPHICS_MODE": "remastered",
        "ZHR_MSAA": "1",
        "ZHR_SMAA": "0",
        "ZHR_MESH_SMOOTHING": "0",
    },
    "remastered_tess": {
        "ZHR_GRAPHICS_MODE": "remastered",
        "ZHR_MSAA": "1",
        "ZHR_SMAA": "0",
        "ZHR_MESH_SMOOTHING": "1",
    },
    "remastered_ultra": {
        "ZHR_GRAPHICS_MODE": "remastered",
        "ZHR_MSAA": "4",
        "ZHR_SMAA": "1",
        "ZHR_MESH_SMOOTHING": "1",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict[str, str]:
    def _run(args: list[str]) -> str:
        try:
            r = subprocess.run(
                ["git", "-C", str(REPO_ROOT), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return r.stdout.strip()
        except Exception:
            return ""

    return {
        "commit": _run(["rev-parse", "--short", "HEAD"]),
        "commit_full": _run(["rev-parse", "HEAD"]),
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": "true" if _run(["status", "--porcelain"]) else "false",
    }


def resolve_exe_and_gamedir(exe_arg: str | None, game_dir_arg: str | None) -> tuple[Path, Path]:
    exe = Path(exe_arg) if exe_arg else DEFAULT_EXE
    if not exe.is_file():
        candidate = REPO_ROOT / "build" / "win64-vulkan" / "GeneralsMD" / "RelWithDebInfo" / "generalszh.exe"
        if candidate.is_file():
            exe = candidate
    if not exe.is_file():
        raise FileNotFoundError(f"Game executable not found: {exe}")

    game_dir = Path(game_dir_arg) if game_dir_arg else (DEFAULT_GAME_DIR if DEFAULT_GAME_DIR.is_dir() else exe.parent)
    return exe, game_dir


def clean_bench_env(base_env: dict[str, str]) -> dict[str, str]:
    env = dict(base_env)
    for k in list(env.keys()):
        if k.startswith(("ZHR_BENCH_", "ZHR_AB_CAPTURE_", "ZHR_HEADLESS_SKIRMISH_", "ZHR_AUTO_SKIRMISH_")):
            del env[k]
    return env


def run_engine(
    exe: Path,
    game_dir: Path,
    args: list[str],
    env_overrides: dict[str, str],
    timeout_sec: int,
    log_path: Path | None = None,
) -> tuple[int, str]:
    env = clean_bench_env(os.environ)
    env.update(env_overrides)
    cmd = [str(exe), *args]
    proc = subprocess.run(
        cmd,
        cwd=str(game_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(combined, encoding="utf-8", errors="replace")
    return proc.returncode, combined


def cmd_discover(args: argparse.Namespace) -> int:
    exe, game_dir = resolve_exe_and_gamedir(args.exe, args.game_dir)
    replay = Path(args.replay).resolve()
    if not replay.is_file():
        print(f"ERROR: replay not found: {replay}", file=sys.stderr)
        return 1

    out_dir = Path(args.out).resolve() if args.out else (DEFAULT_RESULTS_ROOT / f"discover_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[discover] Scanning {replay.name} (window={args.window} frames)...")
    rc, out = run_engine(
        exe,
        game_dir,
        ["-useCwd", "-headless", "-replay", str(replay)],
        {
            "ZHR_BENCH_MODE": "discover",
            "ZHR_BENCH_OUT_DIR": str(out_dir),
            "ZHR_BENCH_WINDOW_FRAMES": str(args.window),
            "ZHR_BENCH_END_FRAME": str(args.max_frames or 0),
        },
        timeout_sec=args.timeout,
        log_path=out_dir / "engine.log",
    )
    disc_path = out_dir / "discovery.json"
    if not disc_path.is_file():
        print(f"ERROR: discovery.json not produced (rc={rc})\n{out}", file=sys.stderr)
        return 1

    disc = json.loads(disc_path.read_text(encoding="utf-8"))
    print(f"\nSimulated {disc['simulated_frames']} frames ({disc['simulated_frames']/30.0/60.0:.1f} min) | CRC mismatches: {disc['crc_mismatches']}/{disc['crc_checks']}")
    print("Top peak giant-battle windows:")
    for w in disc.get("top_windows", []):
        t0 = w["start_frame"] / 30.0
        t1 = w["end_frame"] / 30.0
        print(
            f"  #{w['rank']}: frames [{w['start_frame']}..{w['end_frame']}) ({t0:.0f}s..{t1:.0f}s) | "
            f"score={w['avg_score']:.1f} (max {w['max_score']:.1f}) | combat_units={w['avg_combat_units']:.0f} "
            f"hot_units={w['avg_hot_units']:.0f} firing={w['avg_hot_firing']:.0f} damaged={w['avg_hot_damaged']:.0f} | "
            f"camera={w['recommended_fixed_camera']}"
        )
    print(f"Saved: {disc_path}")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    exe, game_dir = resolve_exe_and_gamedir(args.exe, args.game_dir)
    rep_out = Path(args.out).resolve()
    rep_out.parent.mkdir(parents=True, exist_ok=True)
    work_dir = rep_out.parent / f".record_work_{rep_out.stem}"
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"[record] Generating 8-player (1 Observer + 7 Brutal AI) giant battle replay on '{args.map}'...")
    print(f"         frames={args.frames} ({args.frames/30.0/60.0:.1f} min), cash=${args.cash}, seed={args.seed}")
    rc, out = run_engine(
        exe,
        game_dir,
        ["-useCwd", "-headlessRender", "-noshellmap", "-nologo", "-xres", "1280", "-yres", "720"],
        {
            "ZHR_BENCH_MODE": "record",
            "ZHR_BENCH_OUT_DIR": str(work_dir),
            "ZHR_BENCH_RECORD_MAP": args.map,
            "ZHR_BENCH_RECORD_OUT": str(rep_out),
            "ZHR_BENCH_RECORD_CASH": str(args.cash),
            "ZHR_BENCH_RECORD_SEED": str(args.seed),
            "ZHR_BENCH_END_FRAME": str(args.frames),
        },
        timeout_sec=args.timeout,
        log_path=work_dir / "record.log",
    )
    if rc != 0 or not rep_out.is_file():
        print(f"ERROR: recording failed (rc={rc})\n{out}", file=sys.stderr)
        return 1

    print(f"[record] Saved replay: {rep_out} ({rep_out.stat().st_size} bytes)")
    for line in out.splitlines():
        if "[ZHR-BENCH]" in line:
            print("  " + line)

    # Immediately run hotspot discovery + CRC verification on the newly recorded replay
    print(f"[record] Running hotspot discovery & CRC verification on {rep_out.name}...")
    rc2, out2 = run_engine(
        exe,
        game_dir,
        ["-useCwd", "-headless", "-replay", str(rep_out)],
        {
            "ZHR_BENCH_MODE": "discover",
            "ZHR_BENCH_OUT_DIR": str(work_dir),
            "ZHR_BENCH_WINDOW_FRAMES": str(args.window),
        },
        timeout_sec=args.timeout,
        log_path=work_dir / "discover.log",
    )
    disc_path = work_dir / "discovery.json"
    if rc2 != 0 or not disc_path.is_file():
        print(f"ERROR: discovery failed (rc={rc2})\n{out2}", file=sys.stderr)
        return 1

    disc = json.loads(disc_path.read_text(encoding="utf-8"))
    top_windows = disc.get("top_windows", [])
    if not top_windows:
        print("ERROR: no battle windows discovered in replay!", file=sys.stderr)
        return 1

    best = top_windows[0]
    manifest_path = rep_out.with_suffix(".manifest.json")
    manifest = {
        "name": rep_out.stem,
        "description": f"8-player (1 Observer + 7 Brutal AI Generals) giant battle on {args.map} (${args.cash} starting cash)",
        "replay_file": rep_out.name,
        "replay_sha256": sha256_file(rep_out),
        "replay_bytes": rep_out.stat().st_size,
        "map": args.map,
        "seed": args.seed,
        "starting_cash": args.cash,
        "total_frames": disc["simulated_frames"],
        "strict_crc": disc["crc_mismatches"] == 0 and disc["crc_checks"] > 0,
        "verified_crc_checks": disc["crc_checks"],
        "verified_crc_mismatches": disc["crc_mismatches"],
        "default_window": {
            "start_frame": best["start_frame"],
            "end_frame": best["end_frame"],
            "warmup_frames": 60,
            "avg_score": best["avg_score"],
            "avg_combat_units": best["avg_combat_units"],
            "avg_hot_units": best["avg_hot_units"],
            "avg_hot_firing": best["avg_hot_firing"],
            "avg_hot_damaged": best["avg_hot_damaged"],
            "hot_x": best["hot_x"],
            "hot_y": best["hot_y"],
        },
        "cameras": {
            "fixed": best["recommended_fixed_camera"],
            "orbit": best["recommended_orbit_camera"],
        },
        "top_windows": top_windows,
        "recorded_by_git": git_info(),
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(work_dir, ignore_errors=True)

    print(f"\n[record] Manifest written: {manifest_path}")
    print(f"         Peak battle window: [{best['start_frame']}..{best['end_frame']}) | combat_units={best['avg_combat_units']:.0f} | hot=({best['hot_x']:.0f},{best['hot_y']:.0f})")
    print(f"         CRC checks: {disc['crc_checks'] - disc['crc_mismatches']}/{disc['crc_checks']} matched (strict_crc={manifest['strict_crc']})")
    return 0


def parse_res(res_str: str) -> tuple[int, int]:
    parts = res_str.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{res_str}', expected WxH (e.g. 1920x1080)")
    return int(parts[0]), int(parts[1])


def render_markdown_report(report: dict[str, Any], baseline: dict[str, Any] | None = None) -> str:
    lines: list[str] = []
    meta = report["meta"]
    fx = report["fixture"]
    lines.append(f"# ZeroHourReloaded Giant Battle Replay Benchmark")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`")
    lines.append(f"- **Commit:** `{meta['git']['commit']}` (`{meta['git']['branch']}`, dirty=`{meta['git']['dirty']}`)")
    lines.append(f"- **Host:** `{meta['platform']}` | **GPU:** `{meta.get('gpu_device_name', 'N/A')}` | **Resolution:** `{meta['width']}x{meta['height']}`")
    lines.append(f"- **Replay:** `{fx['replay_name']}` (window `[{fx['start_frame']}..{fx['end_frame']})`, warmup `{fx['warmup_frames']}` frames)")
    lines.append("")

    logic_runs = [r for r in report["runs"] if r["mode"] == "logic"]
    render_runs = [r for r in report["runs"] if r["mode"] == "render"]

    base_by_label: dict[str, dict[str, Any]] = {}
    if baseline:
        for r in baseline.get("runs", []):
            base_by_label[r["label"]] = r

    if logic_runs:
        lines.append("## Pure Simulation Throughput (`-headless`)")
        lines.append("")
        lines.append("| Run | Ticks/s | Speed vs 30 Hz | Logic Mean (ms) | p95 (ms) | p99 (ms) | Active Units (Avg / Max) | CRC |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for r in logic_runs:
            sim = r["simulation"]
            crc = r["crc"]
            delta = ""
            if r["label"] in base_by_label:
                b_tps = base_by_label[r["label"]]["simulation"]["ticks_per_sec"]
                if b_tps > 0:
                    pct = (sim["ticks_per_sec"] - b_tps) / b_tps * 100.0
                    delta = f" ({pct:+.1f}%)"
            lines.append(
                f"| `{r['label']}` | **{sim['ticks_per_sec']:.1f}**{delta} | {sim['sim_speed_ratio']:.2f}x | "
                f"{sim['logic_ms_mean']:.2f} | {sim['logic_ms_p95']:.2f} | {sim['logic_ms_p99']:.2f} | "
                f"{sim['avg_active_units']:.0f} / {sim['max_active_units']} | `{crc['status']}` ({crc['checks']-crc['mismatches']}/{crc['checks']}) |"
            )
        lines.append("")

    if render_runs:
        lines.append("## Vulkan 1.3 Giant Battle Rendering (`-headlessRender`, Uncapped FPS + 30 Hz Logic)")
        lines.append("")
        lines.append("| Preset | Avg FPS | 1% Low | 0.1% Low | Wall (ms) | CPU Draw (ms) | GPU (ms) | Logic (ms) | Draws | Triangles | Particles | Sim Speed | MSAA / SMAA | CRC |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for r in render_runs:
            ren = r["render"]
            sim = r["simulation"]
            gfx = r["graphics"]
            crc = r["crc"]
            delta = ""
            if r["label"] in base_by_label:
                b_fps = base_by_label[r["label"]]["render"]["avg_fps"]
                if b_fps > 0:
                    pct = (ren["avg_fps"] - b_fps) / b_fps * 100.0
                    delta = f" ({pct:+.1f}%)"
            gpu_str = f"{ren['gpu_ms_mean']:.2f}" if ren.get("gpu_ms_samples", 0) > 0 else "N/A"
            aa_str = f"{gfx['msaa_samples']}x / {'ON' if gfx['smaa_enabled'] else 'OFF'}"
            lines.append(
                f"| `{r['label']}` | **{ren['avg_fps']:.1f}**{delta} | {ren['low_1pct_fps']:.1f} | {ren['low_0_1pct_fps']:.1f} | "
                f"{ren['wall_ms_mean']:.2f} | {ren['render_cpu_ms_mean']:.2f} | {gpu_str} | {sim['logic_ms_mean']:.2f} | "
                f"{ren['avg_draw_calls']:.0f} | {ren['avg_triangles']:.0f} | {ren['avg_onscreen_particles']:.0f} | "
                f"{sim['sim_speed_ratio']:.2f}x | {aa_str} | `{crc['status']}` |"
            )
        lines.append("")

    return "\n".join(lines)


def build_svg_fps_chart(render_runs: list[dict[str, Any]]) -> str:
    if not render_runs:
        return ""
    max_fps = max(max(r["render"]["avg_fps"], 1.0) for r in render_runs) * 1.15
    row_h = 54
    pad_l = 190
    pad_r = 70
    chart_w = 560
    total_w = pad_l + chart_w + pad_r
    total_h = 36 + len(render_runs) * row_h + 16
    svg = [
        f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" style="max-width:{total_w}px;font-family:system-ui,-apple-system,sans-serif">',
        f'<rect width="{total_w}" height="{total_h}" rx="10" fill="#0f172a"/>',
        '<text x="16" y="22" fill="#e2e8f0" font-size="13" font-weight="600">Average FPS vs 1% Low vs 0.1% Low (higher is better)</text>',
    ]
    for i, r in enumerate(render_runs):
        y = 38 + i * row_h
        ren = r["render"]
        w_avg = (ren["avg_fps"] / max_fps) * chart_w
        w_1 = (ren["low_1pct_fps"] / max_fps) * chart_w
        w_01 = (ren["low_0_1pct_fps"] / max_fps) * chart_w
        svg.append(f'<text x="{pad_l - 10}" y="{y + 18}" text-anchor="end" fill="#cbd5e1" font-size="12" font-weight="600">{r["label"]}</text>')
        svg.append(f'<rect x="{pad_l}" y="{y + 4}" width="{w_avg:.1f}" height="12" rx="3" fill="#38bdf8"/>')
        svg.append(f'<text x="{pad_l + w_avg + 6:.1f}" y="{y + 14}" fill="#38bdf8" font-size="11" font-weight="600">{ren["avg_fps"]:.1f}</text>')
        svg.append(f'<rect x="{pad_l}" y="{y + 19}" width="{w_1:.1f}" height="10" rx="3" fill="#fbbf24"/>')
        svg.append(f'<text x="{pad_l + w_1 + 6:.1f}" y="{y + 28}" fill="#fbbf24" font-size="10">{ren["low_1pct_fps"]:.1f} (1%)</text>')
        svg.append(f'<rect x="{pad_l}" y="{y + 32}" width="{w_01:.1f}" height="8" rx="3" fill="#f87171"/>')
        svg.append(f'<text x="{pad_l + w_01 + 6:.1f}" y="{y + 40}" fill="#f87171" font-size="10">{ren["low_0_1pct_fps"]:.1f} (0.1%)</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def build_svg_frametime_sparkline(frames_csv: Path, label: str) -> str:
    if not frames_csv.is_file():
        return ""
    vals: list[float] = []
    gpu_vals: list[float] = []
    with frames_csv.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("is_capture") == "1":
                continue
            w = float(row.get("wall_ms", "0") or 0)
            if w > 0:
                vals.append(w)
                g = float(row.get("gpu_ms", "-1") or -1)
                gpu_vals.append(g if g >= 0 else 0.0)
    if len(vals) < 2:
        return ""
    # Downsample to <= 320 points for crisp SVG
    stride = max(1, len(vals) // 320)
    vals = vals[::stride]
    gpu_vals = gpu_vals[::stride]
    max_y = max(max(vals), 16.67) * 1.1
    w, h = 680, 120
    pad_l, pad_r, pad_t, pad_b = 42, 12, 22, 18
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    def to_pts(arr: list[float]) -> str:
        pts = []
        n = max(1, len(arr) - 1)
        for idx, v in enumerate(arr):
            x = pad_l + (idx / n) * pw
            y = pad_t + ph - min(v, max_y) / max_y * ph
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    y_16 = pad_t + ph - (16.67 / max_y) * ph
    y_33 = pad_t + ph - (33.33 / max_y) * ph
    svg = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;font-family:system-ui,sans-serif">',
        f'<rect width="{w}" height="{h}" rx="8" fill="#0f172a"/>',
        f'<text x="12" y="15" fill="#e2e8f0" font-size="11" font-weight="600">{label} — Frame Time (cyan=wall ms, green=GPU ms)</text>',
        f'<line x1="{pad_l}" y1="{y_16:.1f}" x2="{w-pad_r}" y2="{y_16:.1f}" stroke="#334155" stroke-dasharray="3,3"/>',
        f'<text x="{pad_l-4}" y="{y_16+3:.1f}" text-anchor="end" fill="#64748b" font-size="9">16.7</text>',
    ]
    if 33.33 < max_y:
        svg.append(f'<line x1="{pad_l}" y1="{y_33:.1f}" x2="{w-pad_r}" y2="{y_33:.1f}" stroke="#475569" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{pad_l-4}" y="{y_33+3:.1f}" text-anchor="end" fill="#64748b" font-size="9">33.3</text>')
    if any(g > 0 for g in gpu_vals):
        svg.append(f'<polyline fill="none" stroke="#4ade80" stroke-width="1.3" points="{to_pts(gpu_vals)}"/>')
    svg.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="1.4" points="{to_pts(vals)}"/>')
    svg.append("</svg>")
    return "\n".join(svg)


def render_html_report(report: dict[str, Any], out_dir: Path) -> str:
    meta = report["meta"]
    fx = report["fixture"]
    render_runs = [r for r in report["runs"] if r["mode"] == "render"]
    logic_runs = [r for r in report["runs"] if r["mode"] == "logic"]
    fps_svg = build_svg_fps_chart(render_runs)

    sparklines = []
    shots = []
    for r in render_runs:
        run_dir = out_dir / r["label"]
        sp = build_svg_frametime_sparkline(run_dir / "frames.csv", r["label"])
        if sp:
            sparklines.append(sp)
        shot = run_dir / "battle_mid.png"
        if shot.is_file():
            rel = f"{r['label']}/battle_mid.png"
            shots.append(f'<div class="shot"><img src="{rel}" alt="{r["label"]}"/><div class="cap">{r["label"]} ({r["render"]["avg_fps"]:.1f} FPS, {r["render"]["avg_triangles"]:.0f} tris)</div></div>')

    rows_html = []
    for r in render_runs:
        ren = r["render"]
        sim = r["simulation"]
        gfx = r["graphics"]
        gpu_s = f'{ren["gpu_ms_mean"]:.2f}' if ren.get("gpu_ms_samples", 0) > 0 else "N/A"
        rows_html.append(
            f"<tr><td><code>{r['label']}</code></td><td><b>{ren['avg_fps']:.1f}</b></td>"
            f"<td>{ren['low_1pct_fps']:.1f}</td><td>{ren['low_0_1pct_fps']:.1f}</td>"
            f"<td>{ren['wall_ms_mean']:.2f}</td><td>{ren['render_cpu_ms_mean']:.2f}</td>"
            f"<td>{gpu_s}</td><td>{sim['logic_ms_mean']:.2f}</td>"
            f"<td>{ren['avg_draw_calls']:.0f}</td><td>{ren['avg_triangles']:.0f}</td>"
            f"<td>{ren['avg_onscreen_particles']:.0f}</td><td>{gfx['msaa_samples']}x / {'ON' if gfx['smaa_enabled'] else 'OFF'}</td></tr>"
        )

    logic_html = ""
    if logic_runs:
        lr = logic_runs[0]
        sim = lr["simulation"]
        logic_html = (
            f'<div class="card"><h2>Pure Simulation Throughput (-headless)</h2>'
            f'<p><b>{sim["ticks_per_sec"]:.1f} ticks/s</b> ({sim["sim_speed_ratio"]:.2f}x real-time) &middot; '
            f'Logic tick: mean <b>{sim["logic_ms_mean"]:.2f} ms</b>, p95 <b>{sim["logic_ms_p95"]:.2f} ms</b>, p99 <b>{sim["logic_ms_p99"]:.2f} ms</b> &middot; '
            f'Active units: <b>{sim["avg_active_units"]:.0f}</b> (peak {sim["max_active_units"]}) &middot; '
            f'CRC: <code>{lr["crc"]["status"]}</code> ({lr["crc"]["checks"]-lr["crc"]["mismatches"]}/{lr["crc"]["checks"]})</p></div>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ZeroHourReloaded Giant Battle Benchmark</title>
<style>
  body {{ background:#020617; color:#e2e8f0; font-family:system-ui,-apple-system,sans-serif; margin:24px auto; max-width:1180px; padding:0 16px; }}
  h1,h2 {{ color:#f8fafc; }}
  .meta {{ color:#94a3b8; font-size:13px; margin-bottom:20px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:12px; padding:16px 20px; margin-bottom:18px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid #1e293b; text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:#94a3b8; font-weight:600; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
  .shot img {{ width:100%; border-radius:8px; border:1px solid #334155; }}
  .cap {{ font-size:12px; color:#94a3b8; margin-top:4px; }}
</style>
</head>
<body>
  <h1>ZeroHourReloaded — Giant Battle Replay Benchmark</h1>
  <div class="meta">
    Commit <code>{meta['git']['commit']}</code> ({meta['git']['branch']}) &middot;
    GPU: <b>{meta.get('gpu_device_name', 'N/A')}</b> &middot;
    Resolution: <b>{meta['width']}x{meta['height']}</b> &middot;
    Replay: <code>{fx['replay_name']}</code> frames <code>[{fx['start_frame']}..{fx['end_frame']})</code>
  </div>
  {logic_html}
  <div class="card">
    <h2>Vulkan 1.3 Render Comparison</h2>
    {fps_svg}
    <table style="margin-top:16px">
      <thead><tr><th>Preset</th><th>Avg FPS</th><th>1% Low</th><th>0.1% Low</th><th>Wall ms</th><th>CPU Draw ms</th><th>GPU ms</th><th>Logic ms</th><th>Draws</th><th>Triangles</th><th>Particles</th><th>AA</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Per-Frame Frametime Timelines</h2>
    <div class="grid">{''.join(f'<div>{s}</div>' for s in sparklines)}</div>
  </div>
  {f'<div class="card"><h2>Battle Verification Captures</h2><div class="grid">{"".join(shots)}</div></div>' if shots else ''}
</body>
</html>
"""


def load_fixture(args: argparse.Namespace) -> dict[str, Any]:
    if args.replay:
        rep = Path(args.replay).resolve()
        if not rep.is_file():
            raise FileNotFoundError(f"Replay not found: {rep}")
        return {
            "replay_path": rep,
            "replay_name": rep.name,
            "replay_sha256": sha256_file(rep),
            "start_frame": args.start_frame if args.start_frame is not None else 0,
            "end_frame": args.end_frame if args.end_frame is not None else 450,
            "warmup_frames": args.warmup,
            "strict_crc": bool(args.strict_crc),
            "cameras": {
                "fixed": args.camera_spec or "replay",
                "orbit": args.camera_spec or "replay",
            },
        }

    manifest_path = Path(args.manifest).resolve() if args.manifest else DEFAULT_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Fixture manifest not found: {manifest_path}\n"
            f"Generate one first with: python scripts/benchmark-replay.py record --out benchmarks/replays/twilight_flame_giant_battle.rep"
        )
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    rep = (manifest_path.parent / m["replay_file"]).resolve()
    if not rep.is_file():
        raise FileNotFoundError(f"Manifest replay missing: {rep}")
    win = m["default_window"]
    return {
        "manifest_path": str(manifest_path),
        "replay_path": rep,
        "replay_name": rep.name,
        "replay_sha256": sha256_file(rep),
        "start_frame": args.start_frame if args.start_frame is not None else int(win["start_frame"]),
        "end_frame": args.end_frame if args.end_frame is not None else int(win["end_frame"]),
        "warmup_frames": args.warmup if args.warmup is not None else int(win.get("warmup_frames", 60)),
        "strict_crc": bool(args.strict_crc or m.get("strict_crc", False)),
        "cameras": m.get("cameras", {"fixed": "replay", "orbit": "replay"}),
    }


def cmd_run(args: argparse.Namespace) -> int:
    exe, game_dir = resolve_exe_and_gamedir(args.exe, args.game_dir)
    fx = load_fixture(args)
    width, height = parse_res(args.res)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out).resolve() if args.out else (DEFAULT_RESULTS_ROOT / f"bench_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_plan: list[dict[str, Any]] = []
    if args.suite in ("full", "quick", "logic"):
        runs_plan.append({
            "label": "logic_headless",
            "mode": "logic",
            "camera_spec": "replay",
            "env": {},
        })

    if args.suite in ("full", "quick", "render"):
        preset_names = ["classic", "remastered_ultra"] if args.suite == "quick" else list(RENDER_PRESETS.keys())
        if args.presets:
            preset_names = [p.strip() for p in args.presets.split(",") if p.strip()]
        cam_modes = ["fixed", "orbit"] if args.camera == "both" else [args.camera]
        for cam in cam_modes:
            cam_spec = args.camera_spec if args.camera_spec else fx["cameras"].get(cam, "replay")
            for pname in preset_names:
                if pname not in RENDER_PRESETS:
                    raise ValueError(f"Unknown preset '{pname}', valid: {', '.join(RENDER_PRESETS)}")
                label = pname if len(cam_modes) == 1 else f"{pname}_{cam}"
                runs_plan.append({
                    "label": label,
                    "mode": "render",
                    "camera_spec": cam_spec,
                    "env": dict(RENDER_PRESETS[pname]),
                })

    print(f"=== ZeroHourReloaded Giant Battle Replay Benchmark ===")
    print(f"Replay : {fx['replay_name']}  window=[{fx['start_frame']}..{fx['end_frame']})  warmup={fx['warmup_frames']}  res={width}x{height}")
    print(f"Output : {out_dir}")
    print(f"Runs   : {', '.join(r['label'] for r in runs_plan)}\n")

    results: list[dict[str, Any]] = []
    gpu_device_name = ""
    any_failed = False

    for step in runs_plan:
        label = step["label"]
        run_dir = out_dir / label
        run_dir.mkdir(parents=True, exist_ok=True)
        env = {
            "ZHR_BENCH_MODE": step["mode"],
            "ZHR_BENCH_LABEL": label,
            "ZHR_BENCH_OUT_DIR": str(run_dir),
            "ZHR_BENCH_START_FRAME": str(fx["start_frame"]),
            "ZHR_BENCH_END_FRAME": str(fx["end_frame"]),
            "ZHR_BENCH_WARMUP_FRAMES": str(fx["warmup_frames"]),
            "ZHR_BENCH_STRICT_CRC": "1" if fx["strict_crc"] else "0",
            "ZHR_BENCH_HIDE_HUD": "0" if args.show_hud else "1",
            "ZHR_BENCH_CAPTURE_SHOTS": "0" if args.no_shots else "1",
            "ZHR_BENCH_LOCKSTEP_RENDER": "1" if args.lockstep else "0",
            "ZHR_BENCH_CAMERA": step["camera_spec"],
            **step["env"],
        }
        if step["mode"] == "logic":
            cli = ["-useCwd", "-headless", "-replay", str(fx["replay_path"])]
        else:
            cli = [
                "-useCwd",
                "-headlessRender",
                "-nologo",
                "-xres", str(width),
                "-yres", str(height),
                "-replay", str(fx["replay_path"]),
            ]

        print(f"--> Running [{label}] ({step['mode']})...", flush=True)
        rc, out = run_engine(exe, game_dir, cli, env, timeout_sec=args.timeout, log_path=run_dir / "engine.log")
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            print(f"    FAILED (rc={rc}): no summary.json produced. See {run_dir / 'engine.log'}", file=sys.stderr)
            any_failed = True
            continue

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("graphics", {}).get("device_name") and not gpu_device_name:
            gpu_device_name = summary["graphics"]["device_name"]
        results.append(summary)

        if step["mode"] == "logic":
            s = summary["simulation"]
            print(f"    OK: {s['ticks_per_sec']:.1f} ticks/s ({s['sim_speed_ratio']:.2f}x RT) | logic_ms mean={s['logic_ms_mean']:.2f} p95={s['logic_ms_p95']:.2f} | units={s['avg_active_units']:.0f} | crc={summary['crc']['status']}")
        else:
            r = summary["render"]
            s = summary["simulation"]
            gpu_s = f"{r['gpu_ms_mean']:.2f}ms" if r.get("gpu_ms_samples", 0) > 0 else "N/A"
            print(f"    OK: {r['avg_fps']:.1f} FPS (1%={r['low_1pct_fps']:.1f}, 0.1%={r['low_0_1pct_fps']:.1f}) | wall={r['wall_ms_mean']:.2f}ms cpu={r['render_cpu_ms_mean']:.2f}ms gpu={gpu_s} | draws={r['avg_draw_calls']:.0f} tris={r['avg_triangles']:.0f} | crc={summary['crc']['status']}")
        if not summary.get("valid", False) or rc != 0:
            any_failed = True

    baseline = None
    if args.compare:
        bpath = Path(args.compare).resolve()
        if bpath.is_file():
            baseline = json.loads(bpath.read_text(encoding="utf-8"))

    report = {
        "meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "git": git_info(),
            "exe": str(exe),
            "width": width,
            "height": height,
            "gpu_device_name": gpu_device_name,
        },
        "fixture": {
            "replay_name": fx["replay_name"],
            "replay_sha256": fx["replay_sha256"],
            "start_frame": fx["start_frame"],
            "end_frame": fx["end_frame"],
            "warmup_frames": fx["warmup_frames"],
            "strict_crc": fx["strict_crc"],
        },
        "runs": results,
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown_report(report, baseline)
    (out_dir / "report.md").write_text(md + "\n", encoding="utf-8")
    html = render_html_report(report, out_dir)
    (out_dir / "report.html").write_text(html, encoding="utf-8")

    print("\n" + md)
    print(f"Reports written to:\n  JSON: {out_dir / 'report.json'}\n  MD  : {out_dir / 'report.md'}\n  HTML: {out_dir / 'report.html'}")
    return 1 if any_failed else 0


def cmd_verify_parity(args: argparse.Namespace) -> int:
    """Compare continuous rendering from frame 0 vs fast-forward + pre-roll over a short battle window."""
    exe, game_dir = resolve_exe_and_gamedir(args.exe, args.game_dir)
    fx = load_fixture(args)
    start_f = args.start_frame if args.start_frame is not None else 180
    end_f = args.end_frame if args.end_frame is not None else (start_f + 90)
    out_dir = DEFAULT_RESULTS_ROOT / f"parity_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_spec = fx["cameras"].get("fixed", "replay")

    summaries = {}
    for name, warmup in [("continuous", start_f), ("fastforward", 60)]:
        rdir = out_dir / name
        rdir.mkdir(parents=True, exist_ok=True)
        print(f"[verify-parity] Running {name} (window=[{start_f}..{end_f}), warmup={warmup})...")
        rc, _ = run_engine(
            exe,
            game_dir,
            ["-useCwd", "-headlessRender", "-nologo", "-xres", "1280", "-yres", "720", "-replay", str(fx["replay_path"])],
            {
                "ZHR_BENCH_MODE": "render",
                "ZHR_BENCH_LABEL": name,
                "ZHR_BENCH_OUT_DIR": str(rdir),
                "ZHR_BENCH_START_FRAME": str(start_f),
                "ZHR_BENCH_END_FRAME": str(end_f),
                "ZHR_BENCH_WARMUP_FRAMES": str(warmup),
                "ZHR_BENCH_LOCKSTEP_RENDER": "1",
                "ZHR_BENCH_CAMERA": cam_spec,
                "ZHR_BENCH_STRICT_CRC": "1" if fx["strict_crc"] else "0",
                **RENDER_PRESETS["remastered_base"],
            },
            timeout_sec=args.timeout,
            log_path=rdir / "engine.log",
        )
        spath = rdir / "summary.json"
        if rc != 0 or not spath.is_file():
            print(f"ERROR: parity run '{name}' failed (rc={rc})", file=sys.stderr)
            return 1
        summaries[name] = json.loads(spath.read_text(encoding="utf-8"))

    c = summaries["continuous"]
    f = summaries["fastforward"]
    draw_diff = abs(c["render"]["avg_draw_calls"] - f["render"]["avg_draw_calls"]) / max(1.0, c["render"]["avg_draw_calls"]) * 100.0
    tri_diff = abs(c["render"]["avg_triangles"] - f["render"]["avg_triangles"]) / max(1.0, c["render"]["avg_triangles"]) * 100.0
    part_diff = abs(c["render"]["avg_world_particles"] - f["render"]["avg_world_particles"]) / max(1.0, c["render"]["avg_world_particles"]) * 100.0
    print(f"\n[verify-parity] Results ({out_dir}):")
    print(f"  Continuous  : draws={c['render']['avg_draw_calls']:.1f} tris={c['render']['avg_triangles']:.0f} particles={c['render']['avg_world_particles']:.1f} crc={c['crc']['status']}")
    print(f"  Fast-Forward: draws={f['render']['avg_draw_calls']:.1f} tris={f['render']['avg_triangles']:.0f} particles={f['render']['avg_world_particles']:.1f} crc={f['crc']['status']}")
    print(f"  Delta       : draws={draw_diff:.2f}% tris={tri_diff:.2f}% particles={part_diff:.2f}%")
    ok = (draw_diff < 3.0 and tri_diff < 3.0 and c["crc"]["mismatches"] == f["crc"]["mismatches"])
    print(f"  Parity PASS : {ok}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="ZeroHourReloaded Giant Battle Replay Benchmark")
    parser.add_argument("--exe", help="Path to generalszh-vulkan64.exe")
    parser.add_argument("--game-dir", help="Path to Zero Hour data directory")
    parser.add_argument("--timeout", type=int, default=600, help="Per-run timeout in seconds")

    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run logic + Vulkan render benchmark suite")
    p_run.add_argument("--suite", choices=["full", "quick", "logic", "render"], default="full")
    p_run.add_argument("--manifest", help="Path to fixture .manifest.json")
    p_run.add_argument("--replay", help="Override replay .rep path directly")
    p_run.add_argument("--start-frame", type=int)
    p_run.add_argument("--end-frame", type=int)
    p_run.add_argument("--warmup", type=int, default=60)
    p_run.add_argument("--res", default="1920x1080")
    p_run.add_argument("--camera", choices=["fixed", "orbit", "both"], default="fixed")
    p_run.add_argument("--camera-spec", help="Explicit camera spec (fixed:x,y,h,ang,pitch or orbit:x,y,r,h,pitch,dps)")
    p_run.add_argument("--presets", help="Comma-separated render presets (classic,remastered_base,remastered_tess,remastered_ultra)")
    p_run.add_argument("--lockstep", action="store_true", help="1:1 lockstep render mode")
    p_run.add_argument("--strict-crc", action="store_true")
    p_run.add_argument("--show-hud", action="store_true")
    p_run.add_argument("--no-shots", action="store_true")
    p_run.add_argument("--compare", help="Baseline report.json for regression delta comparison")
    p_run.add_argument("--out", help="Output directory")
    p_run.set_defaults(func=cmd_run)

    p_rec = sub.add_parser("record", help="Generate a deterministic 8-player Brutal AI giant battle replay + manifest")
    p_rec.add_argument("--out", required=True, help="Output .rep file path")
    p_rec.add_argument("--map", default="twilight flame", help="Multiplayer map name substring")
    p_rec.add_argument("--frames", type=int, default=15000, help="Logic frames to record (15000 = 8.3 min)")
    p_rec.add_argument("--cash", type=int, default=50000, help="Starting cash per AI general")
    p_rec.add_argument("--seed", type=int, default=133742, help="Deterministic RNG seed")
    p_rec.add_argument("--window", type=int, default=450, help="Peak battle window length in frames (450 = 15s)")
    p_rec.set_defaults(func=cmd_record)

    p_disc = sub.add_parser("discover", help="Scan any .rep file to find peak giant-battle windows & coordinates")
    p_disc.add_argument("--replay", required=True)
    p_disc.add_argument("--window", type=int, default=450)
    p_disc.add_argument("--max-frames", type=int, default=0)
    p_disc.add_argument("--out")
    p_disc.set_defaults(func=cmd_discover)

    p_par = sub.add_parser("verify-parity", help="Verify fast-forward + pre-roll matches continuous rendering")
    p_par.add_argument("--manifest")
    p_par.add_argument("--replay")
    p_par.add_argument("--start-frame", type=int, default=180)
    p_par.add_argument("--end-frame", type=int, default=270)
    p_par.add_argument("--warmup", type=int, default=60)
    p_par.add_argument("--strict-crc", action="store_true")
    p_par.add_argument("--camera-spec")
    p_par.set_defaults(func=cmd_verify_parity)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
