"""
visualize.py
============
Plot forecast results and cold start risk from pipeline outputs.

Usage:
    python visualize.py --output_dir ./output
    python visualize.py --output_dir ./demo_output  # after quickstart_demo.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd


PALETTE = {
    "bg":       "#0d1117",
    "panel":    "#161b22",
    "border":   "#30363d",
    "text":     "#e6edf3",
    "muted":    "#8b949e",
    "blue":     "#58a6ff",
    "green":    "#3fb950",
    "yellow":   "#d29922",
    "red":      "#f85149",
    "purple":   "#bc8cff",
}


def style_ax(ax):
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=8)
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["border"])


def plot_forecast_grid(summary_df: pd.DataFrame, output_dir: Path):
    """One subplot per function: historical + forecast ribbon."""
    funcs = summary_df["func"].unique()[:12]  # max 12 panels
    n = len(funcs)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    
    fig = plt.figure(figsize=(cols * 5, rows * 3.5), facecolor=PALETTE["bg"])
    fig.suptitle("Serverless Request Forecast  •  μ ± 1σ / 95% CI", 
                 color=PALETTE["text"], fontsize=13, fontweight="bold", y=1.01)
    
    gs = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.55, wspace=0.35)
    
    for i, func in enumerate(funcs):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        style_ax(ax)
        
        sub = summary_df[summary_df["func"] == func].reset_index(drop=True)
        x = np.arange(len(sub))
        
        ax.fill_between(x, sub["ci_lower_95"], sub["ci_upper_95"],
                        color=PALETTE["blue"], alpha=0.15, label="95% CI")
        ax.fill_between(x, sub["expected_requests"] - sub["sigma"],
                              sub["expected_requests"] + sub["sigma"],
                        color=PALETTE["blue"], alpha=0.30, label="±1σ")
        ax.plot(x, sub["expected_requests"], color=PALETTE["blue"], lw=1.8, label="μ forecast")
        
        ax.set_title(f"func {func}", color=PALETTE["text"], fontsize=9)
        ax.set_xlabel("t+N (min)", fontsize=8)
        ax.set_ylabel("requests/min", fontsize=8)
        
        if i == 0:
            ax.legend(fontsize=7, facecolor=PALETTE["panel"], labelcolor=PALETTE["text"], 
                      edgecolor=PALETTE["border"])
    
    # Remove unused axes
    for j in range(i + 1, rows * cols):
        fig.add_subplot(gs[j // cols, j % cols]).set_visible(False)
    
    out = output_dir / "forecast_grid.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  Saved → {out}")


def plot_cold_start_heatmap(risk_df: pd.DataFrame, output_dir: Path):
    """Heatmap: functions × time steps, colour = cold start risk %."""
    pivot = risk_df.pivot(index="func", columns="t_step", values="cold_start_risk_pct")
    
    fig, ax = plt.subplots(figsize=(max(10, pivot.shape[1] * 0.4), max(4, pivot.shape[0] * 0.5)),
                           facecolor=PALETTE["bg"])
    style_ax(ax)
    
    cmap = plt.cm.RdYlGn_r
    im = ax.imshow(pivot.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    
    ax.set_xticks(np.arange(0, pivot.shape[1], max(1, pivot.shape[1] // 10)))
    ax.set_xticklabels([f"t+{v}" for v in pivot.columns[::max(1, pivot.shape[1] // 10)]], fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8, color=PALETTE["text"])
    
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Cold Start Risk (%)", color=PALETTE["muted"], fontsize=9)
    cbar.ax.tick_params(colors=PALETTE["muted"])
    
    ax.set_title("Cold Start Risk Heatmap  (red = high risk)", 
                 color=PALETTE["text"], fontsize=12, fontweight="bold")
    ax.set_xlabel("Forecast Step (minutes ahead)", color=PALETTE["muted"])
    ax.set_ylabel("Function", color=PALETTE["muted"])
    
    out = output_dir / "cold_start_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  Saved → {out}")


def plot_risk_timeline(risk_df: pd.DataFrame, output_dir: Path, top_n: int = 5):
    """Line chart of risk % over time for the highest-risk functions."""
    # Pick top N by mean risk
    top_funcs = (
        risk_df.groupby("func")["cold_start_risk_pct"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    
    colors = [PALETTE["red"], PALETTE["yellow"], PALETTE["purple"],
              PALETTE["blue"], PALETTE["green"]]
    
    fig, ax = plt.subplots(figsize=(12, 4), facecolor=PALETTE["bg"])
    style_ax(ax)
    
    for idx, func in enumerate(top_funcs):
        sub = risk_df[risk_df["func"] == func].sort_values("t_step")
        ax.plot(sub["t_step"], sub["cold_start_risk_pct"],
                label=f"func {func}", color=colors[idx % len(colors)], lw=2)
    
    ax.axhline(50, color=PALETTE["yellow"], lw=1, ls="--", alpha=0.7, label="50% threshold")
    ax.axhline(75, color=PALETTE["red"],    lw=1, ls="--", alpha=0.7, label="75% threshold")
    
    ax.set_ylim(0, 100)
    ax.set_xlabel("Forecast Step (minutes ahead)", color=PALETTE["muted"])
    ax.set_ylabel("Cold Start Risk (%)", color=PALETTE["muted"])
    ax.set_title("Cold Start Risk Over Forecast Horizon  (top functions)", 
                 color=PALETTE["text"], fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["text"],
              edgecolor=PALETTE["border"])
    
    out = output_dir / "risk_timeline.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  Saved → {out}")


def plot_sigma_vs_requests(summary_df: pd.DataFrame, output_dir: Path):
    """Scatter: mean requests vs sigma to see uncertainty patterns."""
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=PALETTE["bg"])
    style_ax(ax)
    
    funcs = summary_df["func"].unique()
    cmap = plt.cm.plasma(np.linspace(0.1, 0.9, len(funcs)))
    
    for fi, func in enumerate(funcs):
        sub = summary_df[summary_df["func"] == func]
        ax.scatter(sub["expected_requests"], sub["sigma"],
                   color=cmap[fi], alpha=0.6, s=20, label=f"func {func}")
    
    ax.set_xlabel("Expected Requests / min (μ)", color=PALETTE["muted"])
    ax.set_ylabel("Forecast Uncertainty (σ)", color=PALETTE["muted"])
    ax.set_title("Forecast Uncertainty vs Load", color=PALETTE["text"], fontsize=11, fontweight="bold")
    ax.legend(fontsize=7, facecolor=PALETTE["panel"], labelcolor=PALETTE["text"],
              edgecolor=PALETTE["border"], ncol=2)
    
    out = output_dir / "sigma_vs_requests.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  Saved → {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./demo_output")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    
    forecast_path = output_dir / "forecast_summary.csv"
    risk_path     = output_dir / "cold_start_risk.csv"
    
    if not forecast_path.exists() or not risk_path.exists():
        print(f"❌ Could not find outputs in {output_dir}")
        print("   Run pipeline.py or quickstart_demo.py first.")
        return
    
    summary_df = pd.read_csv(forecast_path)
    risk_df    = pd.read_csv(risk_path)
    
    print(f"\n🎨 Generating visualizations in {output_dir}...")
    plot_forecast_grid(summary_df, output_dir)
    plot_cold_start_heatmap(risk_df, output_dir)
    plot_risk_timeline(risk_df, output_dir)
    plot_sigma_vs_requests(summary_df, output_dir)
    print("\n✅ Done!")


if __name__ == "__main__":
    main()