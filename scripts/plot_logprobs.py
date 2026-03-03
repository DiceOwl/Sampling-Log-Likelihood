"""
Automated plotting scripts for logprob optimization results.

Each plot type is implemented as a separate function, making it easy to
copy-paste and modify for specific needs.

Usage:
    python scripts/plot_logprobs.py results.csv
    python scripts/plot_logprobs.py results.csv --output-dir ./plots
    python scripts/plot_logprobs.py results.csv --plot model_comparison --output-dir ./plots
"""

import argparse
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Set style for all plots
sns.set_style("whitegrid")
sns.set_palette("husl")


# =============================================================================
# PLOT FUNCTIONS - Copy, modify, or create new ones as needed
# =============================================================================


def plot_model_comparison(
    df: pd.DataFrame,
    output_dir: str,
    metric: str = "log_likelihood",
    title: Optional[str] = None,
    figsize: tuple = (10, 6),
) -> None:
    """
    Bar chart comparing log-likelihood across models for each dataset.
    
    Args:
        df: DataFrame with optimization results
        output_dir: Directory to save the plot
        metric: Column to use as metric (log_likelihood, perplexity, etc.)
        title: Custom title (auto-generated if None)
        figsize: Figure size (width, height)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    datasets = df['dataset_name'].unique()
    
    if len(datasets) == 1:
        # Single dataset: simple bar chart
        subset = df.sort_values(metric, ascending=True)
        ax.barh(subset['model_name'], subset[metric], color=sns.color_palette("husl", len(subset)))
        ax.set_xlabel(metric.replace('_', ' ').title())
        ax.set_ylabel("Model")
        ax.set_title(title or f"{metric.replace('_', ' ').title()} by Model - {datasets[0]}")
    else:
        # Multiple datasets: grouped bar chart
        pivot = df.pivot_table(index='model_name', columns='dataset_name', values=metric)
        pivot.plot(kind='barh', ax=ax)
        ax.set_xlabel(metric.replace('_', ' ').title())
        ax.set_ylabel("Model")
        ax.set_title(title or f"{metric.replace('_', ' ').title()} by Model and Dataset")
        ax.legend(title='Dataset')
    
    plt.tight_layout()
    filename = f"model_comparison_{metric}.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.close()
    print(f"Saved: {filename}")



# =============================================================================
# MAIN ORCHESTRATION
# =============================================================================


def plot_model_comparison_grouped(
    df: pd.DataFrame,
    output_dir: str,
    metric: str = "log_likelihood",
    negate_metric: bool = True,
    group_by: str = 'model_name',
    filekey: str = None,
    title: Optional[str] = None,
    figsize: tuple = (14, 10),
) -> None:
    """
    Bar chart comparing metrics across models with grouped configurations.
    
    Features:
    - a) Uses negative metric when the metric is negative (perplexity, loss, etc.)
    - b) Groups entries by model - each model is a group with its own color
    - c) Inside each group, shows one bar per configuration (alpha/beta mode + min_p)
    - d) Shows optimal parameters (temperature, alpha, beta) as annotations
    
    Args:
        df: DataFrame with optimization results
        output_dir: Directory to save the plot
        metric: Column to use as metric (log_likelihood, perplexity, etc.)
        negate_negative_metrics: If True, negate metrics where lower is better
        title: Custom title (auto-generated if None)
        figsize: Figure size (width, height)
    """
    df = df.copy()
    
    if negate_metric:
        plot_metric = f"neg_{metric}"
        df[plot_metric] = -df[metric]
    else:
        plot_metric = metric
    
    # b) Create configuration label (for the bar within each model group)
    df["alpha_beta_mode"] = df["optimized_params"].apply(
        lambda x: "Beta" if "alpha" in x.lower() else "Uniform"
    )
    
    # Handle min_p - convert to string with uniform two decimal places
    df["min_p_str"] = df["min_p"].apply(lambda x: f"{x:.2f}")
    
    # Create configuration key (include group name for unique labels)
    df["config_key"] = (
        df[group_by] + " | " +
        df["alpha_beta_mode"] + " | " + 
        "min_p=" + df["min_p_str"]
    )
    
    # Create display label (without group name for y-axis)
    df["display_label"] = (
        df["alpha_beta_mode"] + " | " + 
        "min_p=" + df["min_p_str"]
    )
    
    # Sort by min_p first, then by alpha_beta_mode (Uniform before Beta), then by metric
    df = df.sort_values(
        by=['min_p', 'alpha_beta_mode', plot_metric],
        ascending=[True, False, True]
    )
    
    # Get unique models and assign colors to each
    groups = sorted(df[group_by].unique())
    n_groups = len(groups)
    color_palette = sns.color_palette("husl", n_groups)
    group_colors = {group: color_palette[i] for i, group in enumerate(groups)}
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Bar positions
    bar_positions = []
    bar_heights = []
    bar_colors = []
    bar_labels = []  # display label for y-axis
    bar_config_keys = []  # config_key for annotation lookup
    bar_errors = []  # Variance estimate for error bars
    bar_ood_pct = []  # OOD percentage for each bar
    
    # Track y positions for each model's bars
    current_y = 0
    group_positions = {}  # model_name -> (start_y, end_y)
    
    # Group data by model
    for group in groups:
        # Sort by min_p first, then by alpha_beta_mode (Uniform before Beta), then by metric within each group
        group_df = df[df[group_by] == group].sort_values(
            by=['min_p', 'alpha_beta_mode', plot_metric],
            ascending=[False, True, True]
        )
        group_start = current_y
        
        for _, row in group_df.iterrows():
            bar_positions.append(current_y)
            bar_heights.append(row[plot_metric])
            bar_colors.append(group_colors[group])
            bar_labels.append(row['display_label'])
            bar_config_keys.append(row['config_key'])
            # Get variance estimate if available
            variance = row.get('variance_estimate', None)
            bar_errors.append(variance if variance is not None and not pd.isna(variance) else 0)
            # Calculate OOD percentage
            n_ood = row.get('n_ood_tokens', None)
            n_tokens = row.get('n_tokens', None)
            if n_ood is not None and n_tokens is not None and n_tokens > 0:
                ood_pct = (n_ood / n_tokens) * 100
            else:
                ood_pct = None
            bar_ood_pct.append(ood_pct)
            current_y += 1
        
        group_positions[group] = (group_start, current_y - 1)
        current_y += 1  # Add spacing between group groups
    
    # Draw bars
    bars = ax.barh(bar_positions, bar_heights, color=bar_colors, height=0.8)
    
    # d) Add OOD percentage inside each bar (near right edge)
    for bar, ood_pct in zip(bars, bar_ood_pct):
        if ood_pct is not None:
            ax.annotate(
                f"ood: {ood_pct:.1f}%",
                xy=(bar.get_width() - 0.02, bar.get_y() + bar.get_height()/2),
                xytext=(0, 0),
                textcoords="offset points",
                fontsize=6,
                va="center",
                ha="right",
                color="white",
                fontweight="bold"
            )
    
    # c) Add parameter annotations
    for bar, height, config_key in zip(bars, bar_heights, bar_config_keys):
        # Find the row data for this bar
        matching_rows = df[df['config_key'] == config_key]
        if len(matching_rows) > 0:
            row = matching_rows.iloc[0]
            # params = f"T={row['temperature']:.2f}, min_p={row['min_p']:.2f}"
            params = f"T={row['temperature']:.2f}"
            if row['alpha_beta_mode'] == "Beta":
                params += f", a={row['alpha']:.2f}, b={row['beta']:.2f}"
            
            ax.annotate(
                params,
                xy=(bar.get_width(), bar.get_y() + bar.get_height()/2),
                xytext=(8, 0),
                textcoords="offset points",
                fontsize=7,
                va="center",
                fontfamily="monospace"
            )
    
    # Set y-tick labels to configuration keys
    ax.set_yticks(bar_positions)
    ax.set_yticklabels(bar_labels, fontsize=8)
    
    # Add model name labels on the right side of the plot
    for group, (start_y, end_y) in group_positions.items():
        mid_y = (start_y + end_y) / 2
        ax.annotate(
            group,
            xy=(ax.get_xlim()[1], mid_y),
            xytext=(10, 0),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            va="center",
            ha="left"
        )
    
    # Draw vertical lines to separate groups
    for group, (start_y, end_y) in group_positions.items():
        ax.axhline(y=end_y + 0.5, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    
    # Set labels and title
    display_metric = metric.replace('_', ' ').title()
    if negate_metric:
        display_metric = f"Negative {display_metric}"
    
    ax.set_xlabel(display_metric)
    ax.set_ylabel("Configuration")
    ax.set_title(title or f"{display_metric} by {group_by} - Grouped by {group_by}")
    
    # Add legend for models
    # from matplotlib.patches import Patch
    # legend_elements = [
    #     Patch(facecolor=group_colors[group], label=group) for group in groups
    # ]
    # ax.legend(handles=legend_elements, loc="lower right", title="Groups", fontsize=8)
    
    plt.tight_layout()
    if filekey:
        filename = f"model_comparison_grouped_{filekey}_{group_by}_{metric}.png"
    else:
        filename = f"model_comparison_grouped_{group_by}_{metric}.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.close()
    print(f"Saved: {filename}")


PLOT_REGISTRY = {
    "model_comparison": plot_model_comparison,
    "model_comparison_grouped": plot_model_comparison_grouped,
}


def generate_all_plots(df: pd.DataFrame, output_dir: str) -> None:
    """Generate all available plots."""
    print(f"\n{'='*50}")
    print("Generating all plots...")
    print(f"{'='*50}\n")
    
    
    for metric in ['log_likelihood', 'log_likelihood_in_dist']:
        # Model comparison grouped per metric
        for dataset in df['dataset_name'].unique():
            sub_df = df[df['dataset_name'] == dataset]
            title = f"Model comparison - {dataset}"
            plot_model_comparison_grouped(df=sub_df, output_dir=output_dir, filekey=dataset, title=title, group_by='model_name', metric=metric, negate_metric=True)

        for model in df['model_name'].unique():
            sub_df = df[df['model_name'] == model]
            title = f"Dataset comparison - {model}"
            plot_model_comparison_grouped(df=sub_df, output_dir=output_dir, filekey=model, title=title, group_by='dataset_name', metric=metric, negate_metric=True)

    
    print(f"\n{'='*50}")
    print(f"All plots saved to: {output_dir}")
    print(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Generate plots from logprob optimization results CSV"
    )
    parser.add_argument(
        "csv_file",
        help="Path to the CSV file with optimization results"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="plots",
        help="Output directory for plots (default: plots)"
    )
    parser.add_argument(
        "--plot", "-p",
        choices=list(PLOT_REGISTRY.keys()) + ["all"],
        default="all",
        help="Which plot to generate (default: all)"
    )
    parser.add_argument(
        "--metric",
        default="log_likelihood",
        help="Metric to use for comparison plots (default: log_likelihood)"
    )
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data from: {args.csv_file}")
    try:
        df = pd.read_csv(args.csv_file)
    except FileNotFoundError:
        print(f"Error: File not found: {args.csv_file}")
        return
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return
    
    print(f"Loaded {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    print(f"Datasets: {df['dataset_name'].unique().tolist()}")
    print(f"Models: {df['model_name'].unique().tolist()}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate plots
    if args.plot == "all":
        generate_all_plots(df, args.output_dir)
    else:
        plot_func = PLOT_REGISTRY[args.plot]
        # Pass additional arguments to plot function
        if args.plot == "model_comparison_grouped":
            plot_func(df, args.output_dir, metric=args.metric)
        else:
            plot_func(df, args.output_dir)
        print(f"\nPlot saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
