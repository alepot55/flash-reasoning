#!/usr/bin/env python3
"""Generate publication-quality benchmark charts for README."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Set style for publication quality
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

# Benchmark data (from actual runs)
BATCH_SIZES = np.array([1, 16, 64, 128, 256])
TREE_LATENCY_MS = np.array([0.089, 0.184, 0.483, 0.912, 1.859])
LINEAR_LATENCY_MS = np.array([0.091, 0.301, 1.102, 2.281, 4.729])
SPEEDUP = LINEAR_LATENCY_MS / TREE_LATENCY_MS

TREE_BW_GBS = np.array([250, 420, 680, 950, 1194])
LINEAR_BW_GBS = np.array([245, 280, 350, 420, 469])
HBM_LIMIT = 900  # RTX 4090

TREE_VRAM_MB = np.array([32, 34, 40, 52, 72])
LINEAR_VRAM_MB = np.array([33, 132, 528, 1056, 2112])

# Colors
TREE_COLOR = "#2ecc71"  # Green
LINEAR_COLOR = "#e74c3c"  # Red
ACCENT_COLOR = "#3498db"  # Blue


def create_speedup_chart(output_path: Path) -> None:
    """Create speedup comparison chart."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Bar chart
    x = np.arange(len(BATCH_SIZES))
    width = 0.6
    
    bars = ax.bar(x, SPEEDUP, width, color=TREE_COLOR, edgecolor="white", linewidth=1.5)
    
    # Add value labels on bars
    for bar, val in zip(bars, SPEEDUP):
        height = bar.get_height()
        ax.annotate(
            f"{val:.2f}×",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=13,
        )
    
    # Reference line at 1x
    ax.axhline(y=1, color="#95a5a6", linestyle="--", linewidth=2, label="Baseline (1×)")
    
    ax.set_xlabel("Batch Size (branches)", fontweight="bold")
    ax.set_ylabel("Speedup (×)", fontweight="bold")
    ax.set_title("Flash-Reasoning Speedup vs Linear Attention", fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(BATCH_SIZES)
    ax.set_ylim(0, 3.0)
    ax.legend(loc="upper left")
    
    # Add subtle gradient background
    ax.set_facecolor("#fafafa")
    
    plt.tight_layout()
    fig.savefig(output_path, transparent=False, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_path}")


def create_bandwidth_chart(output_path: Path) -> None:
    """Create effective bandwidth comparison chart."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Line plots
    ax.plot(
        BATCH_SIZES, TREE_BW_GBS,
        marker="o", markersize=10, linewidth=3,
        color=TREE_COLOR, label="Tree (Flash-Reasoning)",
    )
    ax.plot(
        BATCH_SIZES, LINEAR_BW_GBS,
        marker="s", markersize=10, linewidth=3,
        color=LINEAR_COLOR, label="Linear (Standard)",
    )
    
    # HBM limit line
    ax.axhline(
        y=HBM_LIMIT, color=ACCENT_COLOR, linestyle="--", linewidth=2.5,
        label=f"HBM Limit ({HBM_LIMIT} GB/s)",
    )
    
    # Shade region above HBM (L2 cache territory)
    ax.fill_between(
        BATCH_SIZES, HBM_LIMIT, TREE_BW_GBS,
        where=(TREE_BW_GBS > HBM_LIMIT),
        alpha=0.3, color=TREE_COLOR,
        label="L2 Cache Benefit",
    )
    
    ax.set_xlabel("Batch Size (branches)", fontweight="bold")
    ax.set_ylabel("Effective Bandwidth (GB/s)", fontweight="bold")
    ax.set_title("Memory Bandwidth Utilization", fontweight="bold", pad=15)
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCH_SIZES)
    ax.set_xticklabels(BATCH_SIZES)
    ax.set_ylim(0, 1400)
    ax.legend(loc="upper left")
    ax.set_facecolor("#fafafa")
    
    # Annotate peak
    peak_idx = np.argmax(TREE_BW_GBS)
    ax.annotate(
        f"{TREE_BW_GBS[peak_idx]} GB/s\n(1.33× HBM!)",
        xy=(BATCH_SIZES[peak_idx], TREE_BW_GBS[peak_idx]),
        xytext=(BATCH_SIZES[peak_idx] - 80, TREE_BW_GBS[peak_idx] + 100),
        fontsize=11, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
    )
    
    plt.tight_layout()
    fig.savefig(output_path, transparent=False, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_path}")


def create_vram_chart(output_path: Path) -> None:
    """Create VRAM comparison chart."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(BATCH_SIZES))
    width = 0.35
    
    bars1 = ax.bar(
        x - width / 2, LINEAR_VRAM_MB, width,
        label="Linear (Standard)", color=LINEAR_COLOR, edgecolor="white", linewidth=1.5,
    )
    bars2 = ax.bar(
        x + width / 2, TREE_VRAM_MB, width,
        label="Tree (Flash-Reasoning)", color=TREE_COLOR, edgecolor="white", linewidth=1.5,
    )
    
    # Add reduction percentages
    for i, (lin, tree) in enumerate(zip(LINEAR_VRAM_MB, TREE_VRAM_MB)):
        reduction = (1 - tree / lin) * 100
        if reduction > 50:  # Only annotate significant reductions
            ax.annotate(
                f"-{reduction:.0f}%",
                xy=(x[i] + width / 2, tree),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=TREE_COLOR,
            )
    
    ax.set_xlabel("Batch Size (branches)", fontweight="bold")
    ax.set_ylabel("KV-Cache VRAM (MB)", fontweight="bold")
    ax.set_title("VRAM Usage: 96.6% Reduction at Batch 256", fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(BATCH_SIZES)
    ax.legend(loc="upper left")
    ax.set_facecolor("#fafafa")
    
    plt.tight_layout()
    fig.savefig(output_path, transparent=False, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_path}")


def create_latency_chart(output_path: Path) -> None:
    """Create latency comparison chart."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(
        BATCH_SIZES, LINEAR_LATENCY_MS,
        marker="s", markersize=10, linewidth=3,
        color=LINEAR_COLOR, label="Linear (Standard)",
    )
    ax.plot(
        BATCH_SIZES, TREE_LATENCY_MS,
        marker="o", markersize=10, linewidth=3,
        color=TREE_COLOR, label="Tree (Flash-Reasoning)",
    )
    
    # Fill area between curves
    ax.fill_between(
        BATCH_SIZES, TREE_LATENCY_MS, LINEAR_LATENCY_MS,
        alpha=0.2, color=TREE_COLOR,
    )
    
    ax.set_xlabel("Batch Size (branches)", fontweight="bold")
    ax.set_ylabel("Latency (ms)", fontweight="bold")
    ax.set_title("Decode Latency Comparison", fontweight="bold", pad=15)
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCH_SIZES)
    ax.set_xticklabels(BATCH_SIZES)
    ax.legend(loc="upper left")
    ax.set_facecolor("#fafafa")
    
    # Annotate final speedup
    ax.annotate(
        f"2.54× faster",
        xy=(256, TREE_LATENCY_MS[-1]),
        xytext=(180, 2.5),
        fontsize=12, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
    )
    
    plt.tight_layout()
    fig.savefig(output_path, transparent=False, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_path}")


def main() -> None:
    """Generate all charts."""
    assets_dir = Path(__file__).parent.parent / "assets"
    assets_dir.mkdir(exist_ok=True)
    
    create_speedup_chart(assets_dir / "speedup.png")
    create_bandwidth_chart(assets_dir / "bandwidth.png")
    create_vram_chart(assets_dir / "vram.png")
    create_latency_chart(assets_dir / "latency.png")
    
    print(f"\nAll charts saved to {assets_dir}/")


if __name__ == "__main__":
    main()
