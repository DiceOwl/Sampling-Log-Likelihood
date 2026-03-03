"""
Parameter sweep script for analyzing model behavior across temperature and min_p values.

This script loads an NPZ file containing log-probabilities and ranks for a model/dataset
combination, then sweeps through different temperature and min_p values to compute
log-likelihood for each combination. Results are saved to CSV and visualized as heatmaps.

Usage:
    python scripts/param_sweep.py <npz_file> [--temperatures T1,T2,...] [--min-ps P1,P2,...]
    python scripts/param_sweep.py data/mmlu_qwen7b_logprobs.npz
    python scripts/param_sweep.py data/mmlu_qwen7b_logprobs.npz --temperatures 0.1,0.5,1.0 --min-ps 0.0,0.05,0.1
"""

import argparse
import os
import sys
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Add scripts directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from LogProbs import load_logprobs_npz
from logprob_optimizer import compute_sampling_log_likelihood, PARAMETER_REGISTRY


# Default sweep ranges
DEFAULT_TEMPERATURES = np.concatenate(([0.001], np.arange(0.1, 2.6, 0.1)))
DEFAULT_MIN_PS = [0.0, 0.05, 0.1, 0.2]


def run_param_sweep(
    npz_path: str,
    temperatures: List[float],
    min_ps: List[float],
    alpha: float = 1.0,
    beta: float = 1.0,
    epsilon: float = 0.01,
) -> pd.DataFrame:
    """
    Run a parameter sweep over temperature and min_p values.
    
    Args:
        npz_path: Path to the NPZ file containing logprobs and ranks
        temperatures: List of temperature values to sweep
        min_ps: List of min_p values to sweep
        alpha: Alpha parameter for Beta distribution (default: 1.0)
        beta: Beta parameter for Beta distribution (default: 1.0)
        epsilon: Epsilon value for OOD detection (default: 0.01)
    
    Returns:
        DataFrame with results for each parameter combination
    """
    print(f"Loading data from: {npz_path}")
    logprobs, ranks, metadata = load_logprobs_npz(npz_path)
    
    if metadata:
        print(f"  Model: {metadata.get('model_name', 'unknown')}")
        print(f"  Dataset: {metadata.get('dataset_name', 'unknown')}")
        print(f"  Tokens: {metadata.get('n_tokens', 'unknown')}")
    
    n_tokens = logprobs.shape[0]
    print(f"  Loaded {n_tokens} tokens")
    
    results = []
    total = len(temperatures) * len(min_ps)
    count = 0
    
    print(f"\nRunning sweep over {len(temperatures)} temperatures x {len(min_ps)} min_p values...")
    
    for temp in temperatures:
        for min_p in min_ps:
            count += 1
            
            # Build parameter dict
            params = {
                'temperature': temp,
                'min_p': min_p,
                'alpha': alpha,
                'beta': beta,
                'epsilon': epsilon,
            }
            
            # Compute log-likelihood
            ll, ll_in_dist, n_ood = compute_sampling_log_likelihood(logprobs, ranks, params)
            
            results.append({
                'temperature': temp,
                'min_p': min_p,
                'alpha': alpha,
                'beta': beta,
                'epsilon': epsilon,
                'log_likelihood': ll,
                'log_likelihood_in_dist': ll_in_dist,
                'n_ood_tokens': n_ood,
                'n_tokens': n_tokens,
                'ood_percentage': (n_ood / n_tokens * 100) if n_tokens > 0 else 0,
            })
            
            if count % 20 == 0 or count == total:
                print(f"  Progress: {count}/{total} ({count/total*100:.1f}%)")
    
    df = pd.DataFrame(results)
    print(f"\nSweep complete! Computed {len(df)} parameter combinations.")
    
    return df, metadata


def create_heatmap(
    df: pd.DataFrame,
    output_dir: str,
    metric: str = 'log_likelihood',
    title: Optional[str] = None,
    model_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> None:
    """
    Create a heatmap visualization of the parameter sweep results.
    
    Args:
        df: DataFrame with sweep results
        output_dir: Directory to save the plot
        metric: Which metric to visualize (log_likelihood, log_likelihood_in_dist, ood_percentage)
        title: Custom title for the plot
        model_name: Model name for title
        dataset_name: Dataset name for title
    """
    # Create pivot table for heatmap
    pivot = df.pivot(index='min_p', columns='temperature', values=metric)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Determine colormap based on metric
    if metric == 'ood_percentage':
        cmap = 'YlOrRd'
        fmt = '.1f'
    else:
        cmap = 'viridis'
        fmt = '.2f'
    
    # Create heatmap
    sns.heatmap(
        pivot,
        ax=ax,
        cmap=cmap,
        annot=True,
        fmt=fmt,
        cbar_kws={'label': metric.replace('_', ' ').title()},
        linewidths=0.5,
        linecolor='white',
    )
    
    # Set labels
    ax.set_xlabel('Temperature')
    ax.set_ylabel('min_p')
    
    # Set title
    if title:
        ax.set_title(title)
    elif model_name or dataset_name:
        parts = []
        if model_name:
            parts.append(model_name)
        if dataset_name:
            parts.append(f"on {dataset_name}")
        ax.set_title(f"{metric.replace('_', ' ').title()} - {' '.join(parts)}")
    else:
        ax.set_title(f"{metric.replace('_', ' ').title()} by Temperature and min_p")
    
    plt.tight_layout()
    
    # Save figure with descriptive filename
    os.makedirs(output_dir, exist_ok=True)
    safe_model = (model_name or 'unknown').replace(' ', '_').replace('/', '_')
    safe_dataset = (dataset_name or 'unknown').replace(' ', '_').replace('/', '_')
    filename = f"{safe_model}_{safe_dataset}_alpha{alpha}_beta{beta}_{metric}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved heatmap: {filepath}")


def create_line_plot(
    df: pd.DataFrame,
    output_dir: str,
    metric: str = 'log_likelihood_in_dist',
    negate: bool = True,
    show_ood: bool = True,
    model_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> None:
    """
    Create line plots showing log-likelihood vs temperature for each min_p value.
    
    Args:
        df: DataFrame with sweep results
        output_dir: Directory to save the plot
        metric: Which metric to plot (log_likelihood or log_likelihood_in_dist)
        negate: Whether to negate the metric (to show negative log-likelihood, where lower is better)
        show_ood: Whether to show OOD percentage as dotted lines with right-hand axis
        model_name: Model name for title
        dataset_name: Dataset name for title
    """
    # Create negated version if requested
    plot_metric = f'neg_{metric}' if negate else metric
    if negate:
        df = df.copy()
        df[plot_metric] = -df[metric]
    
    fig, ax1 = plt.subplots(figsize=(12, 8))
    
    # Get unique min_p values and sort them
    min_p_values = sorted(df['min_p'].unique())
    
    # Use a colormap to differentiate lines
    colors = plt.cm.viridis(np.linspace(0, 1, len(min_p_values)))
    
    # Plot main metric lines (solid)
    for i, min_p in enumerate(min_p_values):
        subset = df[df['min_p'] == min_p].sort_values('temperature')
        ax1.plot(
            subset['temperature'],
            subset[plot_metric],
            label=f'min_p={min_p:.2f}',
            color=colors[i],
            linewidth=2,
            marker='o',
            markersize=4,
        )
    
    ax1.set_xlabel('Temperature')
    
    # Set y-label based on metric and negate
    if negate:
        ylabel = 'Negative Sampling Log-Likelihood'
    else:
        ylabel = 'Sampling Log-Likelihood'
    if 'in_dist' in metric:
        ylabel += ' (In-Distribution)'
    ax1.set_ylabel(ylabel)
    
    ax1.grid(True, alpha=0.3)
    
    # If show_ood is enabled, add right-hand axis for OOD percentage
    if show_ood and 'ood_percentage' in df.columns:
        ax2 = ax1.twinx()
        
        # Get unique min_p values and sort them
        min_p_values = sorted(df['min_p'].unique())
        
        # Plot OOD percentage as dotted lines using SAME colors as main lines
        for i, min_p in enumerate(min_p_values):
            subset = df[df['min_p'] == min_p].sort_values('temperature')
            ax2.plot(
                subset['temperature'],
                subset['ood_percentage'],
                color=colors[i],
                linewidth=1.5,
                linestyle='dotted',
                marker=None,
                alpha=0.7,
            )
        
        ax2.set_ylabel('OOD Percentage (%)', color='gray')
        ax2.tick_params(axis='y', labelcolor='gray')
        ax2.set_ylim(bottom=0)
    
    # Set title
    if model_name or dataset_name:
        parts = []
        if model_name:
            parts.append(model_name)
        if dataset_name:
            parts.append(f"on {dataset_name}")
        ax1.set_title(f"{ylabel} vs Temperature - {' '.join(parts)}")
    else:
        ax1.set_title(f"{ylabel} vs Temperature by min_p")
    
    # Create legend for main lines
    lines1, labels1 = ax1.get_legend_handles_labels()
    
    if show_ood and 'ood_percentage' in df.columns:
        from matplotlib.lines import Line2D
        ood_line = Line2D([0], [0], color='gray', linestyle=':', linewidth=1.5, label='OOD %')
        ax1.legend(handles=lines1 + [ood_line], loc='best', fontsize=9)
    else:
        ax1.legend(loc='best', fontsize=9)
    
    plt.tight_layout()
    
    # Save figure with descriptive filename
    os.makedirs(output_dir, exist_ok=True)
    safe_model = (model_name or 'unknown').replace(' ', '_').replace('/', '_')
    safe_dataset = (dataset_name or 'unknown').replace(' ', '_').replace('/', '_')
    metric_suffix = '_in_dist' if 'in_dist' in metric else ''
    filename = f"{safe_model}_{safe_dataset}_alpha{alpha}_beta{beta}_lines{metric_suffix}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved line plot: {filepath}")


def main():
    parser = argparse.ArgumentParser(
        description="Run parameter sweep over temperature and min_p values"
    )
    parser.add_argument(
        "npz_file",
        help="Path to the NPZ file with logprobs data"
    )
    parser.add_argument(
        "--temperatures", "-t",
        type=str,
        default=None,
        help="Comma-separated list of temperature values (default: 0.1,0.2,...,2.0)"
    )
    parser.add_argument(
        "--min-ps", "-m",
        type=str,
        default=None,
        help="Comma-separated list of min_p values (default: 0.0,0.01,...,0.2)"
    )
    parser.add_argument(
        "--alpha", "-a",
        type=float,
        default=1.0,
        help="Alpha parameter for Beta distribution (default: 1.0)"
    )
    parser.add_argument(
        "--beta", "-b",
        type=float,
        default=1.0,
        help="Beta parameter for Beta distribution (default: 1.0)"
    )
    parser.add_argument(
        "--epsilon", "-e",
        type=float,
        default=0.01,
        help="Epsilon value for OOD detection (default: 0.01)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="plots",
        help="Output directory for plots (default: plots)"
    )
    parser.add_argument(
        "--csv-output", "-c",
        type=str,
        default=None,
        help="Output CSV file path (default: param_sweep_{npz_name}.csv)"
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating plots"
    )
    parser.add_argument(
        "--no-ood",
        action="store_true",
        help="Hide OOD percentage lines in line plots"
    )
    
    args = parser.parse_args()
    
    # Parse temperature values
    if args.temperatures:
        temperatures = [float(t.strip()) for t in args.temperatures.split(',')]
    else:
        temperatures = DEFAULT_TEMPERATURES
    
    # Parse min_p values
    if args.min_ps:
        min_ps = [float(m.strip()) for m in args.min_ps.split(',')]
    else:
        min_ps = DEFAULT_MIN_PS
    
    # Run the parameter sweep
    df, metadata = run_param_sweep(
        args.npz_file,
        temperatures,
        min_ps,
        alpha=args.alpha,
        beta=args.beta,
        epsilon=args.epsilon,
    )
    
    # Determine CSV output path
    if args.csv_output:
        csv_path = args.csv_output
    else:
        # Generate default name from NPZ file
        npz_name = os.path.splitext(os.path.basename(args.npz_file))[0]
        csv_path = f"param_sweep_{npz_name}.csv"
    
    # Save to CSV
    df.to_csv(csv_path, index=False)
    print(f"Saved results to: {csv_path}")
    
    # Generate plots unless disabled
    if not args.no_plot:
        # Extract metadata for titles
        model_name = metadata.get('model_name') if metadata else None
        dataset_name = metadata.get('dataset_name') if metadata else None
        
        # Create line plot (negative log-likelihood)
        create_line_plot(
            df, args.output_dir,
            metric='log_likelihood',
            negate=True,
            model_name=model_name,
            dataset_name=dataset_name,
            alpha=args.alpha,
            beta=args.beta,
        )
        
        # Create line plot (negative log-likelihood in distribution)
        create_line_plot(
            df, args.output_dir,
            metric='log_likelihood_in_dist',
            negate=True,
            show_ood=not args.no_ood,
            model_name=model_name,
            dataset_name=dataset_name,
            alpha=args.alpha,
            beta=args.beta,
        )
        
        print(f"\nAll plots saved to: {args.output_dir}")
    
    # Print summary statistics
    print("\n" + "="*50)
    print("Summary Statistics")
    print("="*50)
    print(f"Best log-likelihood: {df['log_likelihood'].max():.4f}")
    best_idx = df['log_likelihood'].idxmax()
    print(f"  at temperature={df.loc[best_idx, 'temperature']}, min_p={df.loc[best_idx, 'min_p']}")
    print(f"Worst log-likelihood: {df['log_likelihood'].min():.4f}")


if __name__ == "__main__":
    main()
