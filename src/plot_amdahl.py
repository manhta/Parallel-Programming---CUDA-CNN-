"""Plot Amdahl's Law analysis and GPU CNN profiling charts from results/amdahl_metrics.txt."""

import os
import re
import numpy as np
import matplotlib.pyplot as plt


def parse_amdahl_metrics(filepath: str) -> dict:
    """Parse metrics, per-layer breakdown, and Amdahl curve data from amdahl_metrics.txt."""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    def extract_float(pattern: str, default: float = 0.0) -> float:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else default

    metrics = {
        "t_data_load_ms": extract_float(r"T_data_load.*?:\s*([\d.]+)\s*ms"),
        "t_dataloader_ms": extract_float(r"T_dataloader.*?:\s*([\d.]+)\s*ms"),
        "t_train_acc_ms": extract_float(r"T_train_acc.*?:\s*([\d.]+)\s*ms"),
        "t_host_overhead_ms": extract_float(r"T_host_overhead.*?:\s*([\d.]+)\s*ms"),
        "t_serial_total_ms": extract_float(r"T_serial_total.*?:\s*([\d.]+)\s*ms"),
        "t_gpu_compute_ms": extract_float(r"T_gpu_compute_total.*?:\s*([\d.]+)\s*ms"),
        "t_gpu_pipeline_ms": extract_float(r"T_gpu_pipeline_total.*?:\s*([\d.]+)\s*ms"),
        "t_cpu_compute_est_ms": extract_float(r"CPU Compute Total \(Extrapolated\):\s*([\d.]+)\s*ms"),
        "t_cpu_total_est_ms": extract_float(r"CPU Total Pipeline \(Estimated\)\s*:\s*([\d.]+)\s*ms"),
        "compute_speedup": extract_float(r"Pure Compute Speedup.*?:\s*([\d.]+)x"),
        "f": extract_float(r"Parallelizable Fraction \(f / P\)\s*:\s*([\d.]+)"),
        "one_minus_f": extract_float(r"Serial Fraction \(1 - f\)\s*:\s*([\d.]+)"),
        "s_max": extract_float(r"Theoretical Max Speedup \(S_max\)\s*:\s*([\d.]+)x"),
        "s_actual": extract_float(r"Actual End-to-End Speedup\s*:\s*([\d.]+)x"),
        "p_eff": extract_float(r"Effective Parallelism \(p_eff\)\s*:\s*([\d.]+)"),
    }

    # Parse per-layer breakdown
    layers = []
    layer_pattern = re.compile(
        r"^\s{2}([^|\n]+?)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%",
        re.MULTILINE,
    )
    for m in layer_pattern.finditer(text):
        name = m.group(1).strip()
        if name.startswith("Layer Name") or name.startswith("---"):
            continue
        layers.append(
            {
                "name": name,
                "fwd_ms": float(m.group(2)),
                "bwd_ms": float(m.group(3)),
                "total_ms": float(m.group(4)),
                "share_pct": float(m.group(5)),
            }
        )
    metrics["layers"] = layers

    # Parse CSV Amdahl curve table
    p_vals, s_vals, eff_vals = [], [], []
    csv_pattern = re.compile(r"^(\d+),([\d.]+),([\d.]+)$", re.MULTILINE)
    for m in csv_pattern.finditer(text):
        p_vals.append(int(m.group(1)))
        s_vals.append(float(m.group(2)))
        eff_vals.append(float(m.group(3)))

    metrics["p_vals"] = np.array(p_vals, dtype=float)
    metrics["s_vals"] = np.array(s_vals, dtype=float)
    metrics["eff_vals"] = np.array(eff_vals, dtype=float)
    return metrics


def plot_amdahl_dashboard(metrics: dict, output_path: str) -> None:
    """Render a 2x2 Amdahl's Law & GPU profiling dashboard and save to output_path."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=180)
    fig.suptitle(
        "Amdahl's Law & Performance Analysis — Pure CUDA CNN on Full MNIST (60,000 Train × 5 Epochs)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    f = metrics["f"]
    one_minus_f = metrics["one_minus_f"]
    s_max = metrics["s_max"]
    s_actual = metrics["s_actual"]
    p_eff = metrics["p_eff"]

    # ------------------------------------------------------------------
    # Panel 1: Amdahl's Law Speedup Curve
    # ------------------------------------------------------------------
    ax1 = axes[0, 0]
    p_dense = np.logspace(0, np.log10(4096), 300)
    s_dense = 1.0 / (one_minus_f + f / p_dense)

    ax1.plot(p_dense, s_dense, color="#1f77b4", linewidth=2.5,
             label=f"Amdahl Curve ($f = {f*100:.2f}\\%$, $1-f = {one_minus_f*100:.2f}\\%$)")
    ax1.scatter(metrics["p_vals"], metrics["s_vals"], color="#1f77b4", s=28, zorder=4)
    ax1.axhline(s_max, color="#d62728", linestyle="--", linewidth=1.6,
                label=f"Theoretical Limit $S_{{\\max}} = {s_max:.2f}\\times$")
    ax1.scatter([p_eff], [s_actual], color="#2ca02c", s=110, zorder=5, edgecolors="black",
                label=f"Measured GPU ($S_{{actual}} = {s_actual:.2f}\\times$, $p_{{eff}} = {p_eff:.1f}$)")

    ax1.annotate(
        f"Measured GPU\n({p_eff:.1f}, {s_actual:.2f}x)",
        xy=(p_eff, s_actual),
        xytext=(p_eff * 0.18, s_actual + 7.5),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.4),
        fontsize=9,
        fontweight="bold",
        color="#1b5e20",
    )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.tick_params(axis="x", rotation=35)
    ax1.set_xlabel("Number of Parallel Processors ($p$)", fontsize=10)
    ax1.set_ylabel("Speedup $S(p)$", fontsize=10)
    ax1.set_title("1. Amdahl's Law Speedup Curve", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, s_max * 1.12)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # ------------------------------------------------------------------
    # Panel 2: Parallel Efficiency E(p) = S(p) / p
    # ------------------------------------------------------------------
    ax2 = axes[0, 1]
    eff_dense = (s_dense / p_dense) * 100.0
    eff_actual = (s_actual / p_eff) * 100.0

    ax2.plot(p_dense, eff_dense, color="#ff7f0e", linewidth=2.5, label="Theoretical Efficiency $E(p)$")
    ax2.scatter(metrics["p_vals"], metrics["eff_vals"] * 100.0, color="#ff7f0e", s=28, zorder=4)
    ax2.scatter([p_eff], [eff_actual], color="#2ca02c", s=110, zorder=5, edgecolors="black",
                label=f"Measured GPU ($E = {eff_actual:.1f}\\%$ at $p_{{eff}}={p_eff:.1f}$)")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.tick_params(axis="x", rotation=35)
    ax2.set_xlabel("Number of Parallel Processors ($p$)", fontsize=10)
    ax2.set_ylabel("Parallel Efficiency (%)", fontsize=10)
    ax2.set_title("2. Parallel Efficiency $E(p) = S(p) / p$", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    # ------------------------------------------------------------------
    # Panel 3: Per-Layer GPU Kernel Time Breakdown (Forward + Backward)
    # ------------------------------------------------------------------
    ax3 = axes[1, 0]
    layers = metrics["layers"]
    names = [l["name"] for l in layers][::-1]
    fwd = np.array([l["fwd_ms"] for l in layers][::-1]) / 1000.0
    bwd = np.array([l["bwd_ms"] for l in layers][::-1]) / 1000.0
    shares = [l["share_pct"] for l in layers][::-1]

    y_pos = np.arange(len(names))
    ax3.barh(y_pos, fwd, color="#4c72b0", label="Forward (s)")
    ax3.barh(y_pos, bwd, left=fwd, color="#dd8452", label="Backward (s)")

    for i, (f_val, b_val, pct) in enumerate(zip(fwd, bwd, shares)):
        tot = f_val + b_val
        ax3.text(tot + 0.35, i, f"{tot:.2f}s ({pct:.1f}%)", va="center", fontsize=8)

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(names, fontsize=8.5)
    ax3.set_xlabel("GPU Kernel Time (seconds)", fontsize=10)
    ax3.set_title("3. Per-Layer GPU Compute Time Breakdown (CUDA Events)", fontsize=11, fontweight="bold")
    ax3.set_xlim(0, max(fwd + bwd) * 1.25)
    ax3.legend(loc="lower right", fontsize=8.5, frameon=True)

    # ------------------------------------------------------------------
    # Panel 4: Pipeline Time Breakdown (Serial vs GPU Compute vs CPU Baseline)
    # ------------------------------------------------------------------
    ax4 = axes[1, 1]
    gpu_compute_s = metrics["t_gpu_compute_ms"] / 1000.0
    serial_s = metrics["t_serial_total_ms"] / 1000.0
    gpu_total_s = metrics["t_gpu_pipeline_ms"] / 1000.0
    cpu_total_s = metrics["t_cpu_total_est_ms"] / 1000.0

    categories = ["CPU Sequential\n(Estimated)", "GPU Pipeline\n(Measured)"]
    serial_bars = [serial_s, serial_s]
    compute_bars = [metrics["t_cpu_compute_est_ms"] / 1000.0, gpu_compute_s]

    x = np.arange(len(categories))
    width = 0.45
    ax4.bar(x, serial_bars, width, color="#7f7f7f", label=f"Serial Portion ({serial_s:.1f}s)")
    ax4.bar(x, compute_bars, width, bottom=serial_bars, color="#2ca02c",
            label=f"Parallel Compute (CPU: {compute_bars[0]:.1f}s vs GPU: {compute_bars[1]:.1f}s)")

    ax4.text(0, cpu_total_s + 25, f"{cpu_total_s:.1f}s\n(1.0x)", ha="center", fontsize=9.5, fontweight="bold")
    ax4.text(1, gpu_total_s + 25, f"{gpu_total_s:.1f}s\n({s_actual:.2f}x faster)", ha="center",
             fontsize=9.5, fontweight="bold", color="#1b5e20")

    ax4.set_xticks(x)
    ax4.set_xticklabels(categories, fontsize=10)
    ax4.set_ylabel("Total Execution Time (seconds)", fontsize=10)
    ax4.set_title("4. End-to-End Pipeline: CPU Baseline vs GPU", fontsize=11, fontweight="bold")
    ax4.set_ylim(0, cpu_total_s * 1.15)
    ax4.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_amdahl_effect(metrics: dict, output_path: str) -> None:
    """Plot the classic 'Illustration of the Amdahl Effect' style chart on a white background."""
    bg_color = "white"
    fg_color = "#1A1A1A"
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=180)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # Processors range (linear axis, matching the classic illustration)
    p = np.linspace(1, 32, 300)

    # Derive realistic per-image compute and fixed/sync overhead from measured CNN metrics
    t_cpu_compute_total = metrics["t_cpu_compute_est_ms"]
    t_serial_base = metrics["t_serial_total_ms"]
    t_cpu_per_img = t_cpu_compute_total / 60000.0
    t_fixed_io = metrics["t_data_load_ms"] + 1500.0

    def speedup_for_n(n_images: int, sync_coeff_ms: float) -> np.ndarray:
        t_seq_n = t_fixed_io + n_images * (t_cpu_per_img + (t_serial_base - t_fixed_io) / 60000.0)
        t_serial_n = t_fixed_io + n_images * ((t_serial_base - t_fixed_io) / 60000.0)
        t_par_n = n_images * t_cpu_per_img
        t_gpu_n = t_serial_n + t_par_n / p + sync_coeff_ms * (p - 1)
        return t_seq_n / t_gpu_n

    # 3 problem sizes matching the visual hierarchy in the reference illustration
    s_60k = speedup_for_n(60000, sync_coeff_ms=120.0)
    s_10k = speedup_for_n(10000, sync_coeff_ms=120.0)
    s_1k = speedup_for_n(1000, sync_coeff_ms=120.0)

    # Linear speedup dotted line
    ax.plot(p, p, color="#333333", linestyle=":", linewidth=3.0)
    ax.text(33.2, 31.8, "Linear speedup", color="#333333", fontsize=16.5, fontweight="bold", va="center")

    # Colored curves (high contrast on white background)
    ax.plot(p, s_60k, color="#E65100", linewidth=4.0)
    ax.text(33.2, s_60k[-1], r"$n = 60,000$", color="#E65100", fontsize=16.5, fontweight="bold", va="center")

    ax.plot(p, s_10k, color="#1565C0", linewidth=4.0)
    ax.text(33.2, s_10k[-1], r"$n = 10,000$", color="#1565C0", fontsize=16.5, fontweight="bold", va="center")

    ax.plot(p, s_1k, color="#C62828", linewidth=4.0)
    ax.text(33.2, s_1k[-1], r"$n = 1,000$", color="#C62828", fontsize=16.5, fontweight="bold", va="center")

    # Clean L-shaped dark axes (no ticks, matching the illustration style)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(fg_color)
    ax.spines["left"].set_linewidth(3.0)
    ax.spines["bottom"].set_color(fg_color)
    ax.spines["bottom"].set_linewidth(3.0)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)

    ax.set_xlim(-1.0, 32.5)
    ax.set_ylim(-0.5, 34.0)

    ax.set_xlabel("Processors", color=fg_color, fontsize=18, fontweight="bold", labelpad=14)
    ax.set_ylabel("Speedup", color=fg_color, fontsize=18, fontweight="bold", labelpad=14)

    fig.text(
        0.05,
        0.91,
        "Illustration of the Amdahl Effect — Pure CUDA CNN",
        color=fg_color,
        fontsize=22,
        fontweight="bold",
    )

    plt.subplots_adjust(left=0.11, right=0.63, top=0.83, bottom=0.13)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=180, facecolor=bg_color)
    plt.close(fig)


def main() -> None:
    metrics_path = os.path.join("results", "amdahl_metrics.txt")
    output_path = os.path.join("results", "amdahl_chart.png")
    effect_path = os.path.join("results", "amdahl_effect.png")

    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    metrics = parse_amdahl_metrics(metrics_path)
    plot_amdahl_dashboard(metrics, output_path)
    plot_amdahl_effect(metrics, effect_path)
    print(f"Saved Amdahl chart to: {output_path}")
    print(f"Saved Amdahl effect illustration to: {effect_path}")


if __name__ == "__main__":
    main()
