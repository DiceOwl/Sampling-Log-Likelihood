"""
Command-line interface for analyzing logprobs and optimizing sampling parameters.

This module provides the CLI entry point and CSV export functionality.
Core optimization logic is imported from logprob_optimizer.py.
"""

from typing import List, Optional, Tuple, Dict, Any
import argparse
import sys
import os
import csv
import numpy as np

from scripts.logprob_optimizer import (
    OptimizationResult,
    OptimizationParameter,
    ParamName,
    PARAMETER_REGISTRY,
    compute_sampling_log_likelihood,
    optimize_sampling_parameters,
)


def export_result_to_csv(
    result: OptimizationResult,
    metadata: Optional[Dict[str, Any]],
    optimized_params: List[str],
    output_path: str,
    append: bool = False
) -> None:
    """
    Export optimization result to CSV file.
    
    Args:
        result: OptimizationResult to export
        metadata: Optional metadata dict with 'model_name' and 'dataset_name'
        optimized_params: List of parameter names that were optimized
        output_path: Path to output CSV file
        append: If True, append to existing file; if False, create new file with header
    """
    # Extract metadata
    model_name = metadata.get('model_name', 'unknown') if metadata else 'unknown'
    dataset_name = metadata.get('dataset_name', 'unknown') if metadata else 'unknown'
    
    # Build row data
    row = {
        'dataset_name': dataset_name,
        'model_name': model_name,
        'optimized_params': ','.join(optimized_params) if optimized_params else '',
        'temperature': result.parameters.get('temperature', PARAMETER_REGISTRY['temperature'].default),
        'alpha': result.parameters.get('alpha', PARAMETER_REGISTRY['alpha'].default),
        'beta': result.parameters.get('beta', PARAMETER_REGISTRY['beta'].default),
        'min_p': result.parameters.get('min_p', PARAMETER_REGISTRY['min_p'].default),
        'epsilon': result.parameters.get('epsilon', PARAMETER_REGISTRY['epsilon'].default),
        'log_likelihood': result.log_likelihood,
        'log_likelihood_in_dist': result.log_likelihood_in_dist if result.log_likelihood_in_dist is not None else '',
        'n_tokens': result.n_total_tokens,
        'n_ood_tokens': result.n_ood_tokens,
        'perplexity': result.perplexity,
        'optimization_success': result.success,
        'variance_estimate': result.variance_estimate if result.variance_estimate is not None else '',
    }
    
    # Define column order
    fieldnames = [
        'dataset_name', 'model_name', 'optimized_params',
        'temperature', 'alpha', 'beta', 'min_p', 'epsilon',
        'log_likelihood', 'log_likelihood_in_dist', 'n_tokens', 'n_ood_tokens', 'perplexity',
        'optimization_success', 'variance_estimate'
    ]
    
    # Check if file exists and whether to write header
    file_exists = os.path.exists(output_path)
    write_header = not file_exists or not append
    
    mode = 'a' if append and file_exists else 'w'
    
    with open(output_path, 'w' if write_header else mode, newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    
    print(f"Results exported to: {output_path}")


def parse_param_value(value: str) -> Tuple[str, float]:
    """Parse a 'name=value' string into (name, value) tuple."""
    if '=' not in value:
        raise argparse.ArgumentTypeError(f"Expected 'name=value' format, got: {value}")
    name, val_str = value.split('=', 1)
    try:
        val = float(val_str)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Expected numeric value, got: {val_str}")
    return name, val


def main():
    """Command-line interface for analyzing logprobs and optimizing sampling parameters."""
    parser = argparse.ArgumentParser(
        description="Analyze logprobs data and optimize sampling parameters."
    )
    parser.add_argument(
        "file",
        nargs='?',
        help="Path to the NPZ file containing logprobs data (required unless --list-params)"
    )
    parser.add_argument(
        "--optimize", "-o",
        type=str,
        default=None,
        help="Comma-separated list of parameters to optimize (default: all non-fixed)"
    )
    parser.add_argument(
        "--fix", "-f",
        type=parse_param_value,
        action='append',
        default=[],
        help="Fix a parameter to a value (format: name=value, e.g., --fix alpha=1.0)"
    )
    parser.add_argument(
        "--set", "-s",
        type=parse_param_value,
        action='append',
        default=[],
        help="Set initial value for a parameter (format: name=value)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible optimization"
    )
    parser.add_argument(
        "--n-random-starts",
        type=int,
        default=4,
        help="Number of random starting points to try (default: 4)"
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Only evaluate the parameters without optimization"
    )
    parser.add_argument(
        "--list-params",
        action="store_true",
        help="List all available parameters and exit"
    )
    parser.add_argument(
        "--export-csv",
        type=str,
        default=None,
        help="Export results to CSV file (specify path, e.g., results.csv)"
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing CSV file instead of overwriting"
    )
    
    args = parser.parse_args()
    
    # Handle --list-params
    if args.list_params:
        print("Available parameters:")
        for name, param in PARAMETER_REGISTRY.items():
            print(f"  {name}: bounds={param.bounds}, default={param.default}")
        return
    
    # Import load function here to avoid circular imports
    from scripts.LogProbs import load_logprobs_npz
    
    # Load the data
    print(f"Loading logprobs from: {args.file}")
    try:
        logprobs, ranks, metadata = load_logprobs_npz(args.file)
    except FileNotFoundError:
        print(f"Error: File not found: {args.file}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error loading file: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Print metadata if available
    if metadata:
        print("\nMetadata:")
        print(f"  Model: {metadata.get('model_name', 'N/A')}")
        print(f"  Dataset: {metadata.get('dataset_name', 'N/A')}")
        print(f"  Samples: {metadata.get('n_samples', 'N/A')}")
        print(f"  Tokens: {metadata.get('n_tokens', 'N/A')}")
    
    # Print data shape
    print(f"\nData shape: {logprobs.shape}")
    n_valid = np.sum(ranks >= 0)
    n_ood = np.sum(ranks < 0)
    print(f"Valid tokens: {n_valid}, OOD tokens: {n_ood}")
    
    # Parse fixed parameters
    fixed_params = dict(args.fix)
    
    # Parse initial values
    initial_values = dict(args.set)
    
    # Parse params to optimize
    params_to_optimize = None
    if args.optimize:
        params_to_optimize = [p.strip() for p in args.optimize.split(',')]
        # Validate parameter names
        for name in params_to_optimize:
            if name not in PARAMETER_REGISTRY:
                print(f"Error: Unknown parameter '{name}'", file=sys.stderr)
                print(f"Available parameters: {list(PARAMETER_REGISTRY.keys())}", file=sys.stderr)
                sys.exit(1)
    
    # Validate fixed and set parameter names
    for name in fixed_params:
        if name not in PARAMETER_REGISTRY:
            print(f"Error: Unknown parameter '{name}' in --fix", file=sys.stderr)
            sys.exit(1)
    
    for name in initial_values:
        if name not in PARAMETER_REGISTRY:
            print(f"Error: Unknown parameter '{name}' in --set", file=sys.stderr)
            sys.exit(1)
    
    if args.eval_only:
        # Evaluate only mode - use fixed params and initial values
        eval_params = {}
        for name, param in PARAMETER_REGISTRY.items():
            if name in fixed_params:
                eval_params[name] = fixed_params[name]
            elif name in initial_values:
                eval_params[name] = initial_values[name]
            else:
                eval_params[name] = param.default
        
        ll, ll_in_dist, n_ood = compute_sampling_log_likelihood(logprobs, ranks, eval_params)
        print(f"\nEvaluation with parameters:")
        for name, val in eval_params.items():
            print(f"  {name}: {val:.6g}")
        print(f"  Avg Log-likelihood: {ll:.6f}")
        if ll_in_dist is not None and n_ood > 0:
            print(f"  Avg Log-likelihood (in-dist): {ll_in_dist:.6f}")
        
        # Create a result object for CSV export
        result = OptimizationResult(
            parameters=eval_params,
            log_likelihood=ll,
            log_likelihood_in_dist=ll_in_dist,
            n_ood_tokens=n_ood,
            n_total_tokens=len(ranks),
            n_iterations=0,
            success=True
        )
        # No parameters were optimized in eval-only mode
        actual_optimized_params = []
    else:
        # Determine which parameters will actually be optimized (for callback display)
        # A parameter is optimized if it's in params_to_optimize AND not fixed
        if params_to_optimize is None:
            # Default: optimize all non-fixed parameters from registry
            display_params = [name for name, param in PARAMETER_REGISTRY.items() 
                             if not param.is_fixed and name not in fixed_params]
        else:
            # User specified: filter to non-fixed
            display_params = [name for name in params_to_optimize 
                             if name not in fixed_params 
                             and not PARAMETER_REGISTRY[name].is_fixed]
        
        # Run optimization with progress callback
        def progress_callback(iteration: int, params: Dict[str, float], avg_ll: float):
            params_str = ", ".join(f"{k}={v:.4f}" for k, v in params.items() 
                                   if k in display_params)
            print(f"\r  Iter {iteration}: {params_str}, avg_ll={avg_ll:.4f}", end="", flush=True)
        
        print("\nOptimizing parameters...")
        result = optimize_sampling_parameters(
            logprobs, ranks,
            params_to_optimize=params_to_optimize,
            fixed_params=fixed_params,
            initial_values=initial_values,
            random_seed=args.seed,
            n_random_starts=args.n_random_starts,
            progress_callback=progress_callback
        )
        
        print("\n\nOptimization Results:")
        print(f"  Success: {result.success}")
        print(f"  Iterations: {result.n_iterations}")
        print(f"  Parameters:")
        for name, val in result.parameters.items():
            # Check if fixed via CLI or registry
            is_fixed = name in fixed_params or PARAMETER_REGISTRY[name].is_fixed
            marker = " (fixed)" if is_fixed else ""
            print(f"    {name}: {val:.6g}{marker}")
        print(f"  Avg Log-likelihood: {result.log_likelihood:.6f}")
        if result.log_likelihood_in_dist is not None and result.n_ood_tokens > 0:
            print(f"  Avg Log-likelihood (in-dist): {result.log_likelihood_in_dist:.6f}")
        print(f"  Valid tokens: {result.n_valid_tokens}, OOD tokens: {result.n_ood_tokens}")
        
        # Determine which parameters were actually optimized
        # If user specified --optimize, only include those (excluding fixed ones)
        # Otherwise, include all non-fixed parameters from registry
        if params_to_optimize is not None:
            actual_optimized_params = [name for name in params_to_optimize
                                       if name not in fixed_params
                                       and not PARAMETER_REGISTRY[name].is_fixed]
        else:
            actual_optimized_params = [name for name, param in PARAMETER_REGISTRY.items()
                                       if name not in fixed_params and not param.is_fixed]
    
    # Export to CSV if requested
    if args.export_csv:
        export_result_to_csv(
            result=result,
            metadata=metadata,
            optimized_params=actual_optimized_params,
            output_path=args.export_csv,
            append=args.append
        )


if __name__ == "__main__":
    main()
