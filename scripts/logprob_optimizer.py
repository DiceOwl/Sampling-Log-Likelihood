"""
Core module for log-probability analysis and sampling parameter optimization.

This module contains the data structures and optimization logic for finding
optimal sampling parameters (temperature, alpha, beta, min_p, epsilon) that
maximize the log-likelihood of observed token sequences.
"""

from typing import List, Optional, Tuple, Dict, Callable, Literal
from dataclasses import dataclass
import warnings
import numpy as np
from scipy import optimize
from scipy.special import betainc


# Type alias for parameter names
ParamName = Literal['temperature', 'alpha', 'beta', 'min_p', 'epsilon']


@dataclass
class OptimizationParameter:
    """
    Represents a parameter that can be optimized.
    
    Attributes:
        name: Unique identifier for the parameter
        bounds: (min, max) tuple defining valid range
        default: Default value when not specified
        fixed_value: If set, parameter is fixed to this value during optimization
    """
    name: ParamName
    bounds: Tuple[float, float]
    default: float
    fixed_value: Optional[float] = None
    
    @property
    def is_fixed(self) -> bool:
        """Check if parameter is fixed during optimization."""
        return self.fixed_value is not None
    
    def get_initial_guess(self, rng: Optional[np.random.Generator] = None) -> float:
        """
        Get initial guess for this parameter.
        
        Args:
            rng: Optional random number generator for random initialization
            
        Returns:
            Fixed value if fixed, random value within bounds if rng provided, else default
        """
        if self.is_fixed:
            return self.fixed_value
        if rng is not None:
            left_boundary, right_boundary = self.bounds
            # 50% uniform in [left_boundary, default], 50% uniform [default, right_boundary]
            if rng.random() < 0.5:
                return rng.uniform(left_boundary, self.default)
            else:
                return rng.uniform(self.default, right_boundary)
        return self.default
    
    def validate_value(self, value: float) -> bool:
        """Check if value is within bounds."""
        return self.bounds[0] <= value <= self.bounds[1]


@dataclass
class OptimizationResult:
    """
    Result of parameter optimization.
    
    Attributes:
        parameters: Dict mapping parameter names to their optimized/fixed values
        log_likelihood: Average log-likelihood achieved (including OOD tokens)
        log_likelihood_in_dist: Average log-likelihood for in-distribution tokens only
        n_ood_tokens: Number of out-of-distribution tokens
        n_total_tokens: Total number of tokens
        n_iterations: Number of optimization iterations
        success: Whether optimization converged successfully
        variance_estimate: Estimate of variance from multiple runs. Computed as the
                          difference between best and second-best log-likelihood after
                          discarding the worst run as an outlier.
    """
    parameters: Dict[str, float]
    log_likelihood: float
    log_likelihood_in_dist: Optional[float]
    n_ood_tokens: int
    n_total_tokens: int
    n_iterations: int
    success: bool
    variance_estimate: Optional[float] = None
    
    @property
    def n_valid_tokens(self) -> int:
        """Number of valid (non-OOD) tokens."""
        return self.n_total_tokens - self.n_ood_tokens
    
    @property
    def perplexity(self) -> float:
        """Perplexity computed from log-likelihood."""
        return np.exp(-self.log_likelihood)


# Registry of all known optimizable parameters
PARAMETER_REGISTRY: Dict[ParamName, OptimizationParameter] = {
    'temperature': OptimizationParameter('temperature', (0.01, 3.0), 1.0),
    'alpha': OptimizationParameter('alpha', (0.01, 10.0), 1.0),
    'beta': OptimizationParameter('beta', (0.01, 10.0), 1.0),
    'min_p': OptimizationParameter('min_p', (0.0, 0.2), 0.00, 0),
    'epsilon': OptimizationParameter('epsilon', (1e-4, 0.1), 0.01, 0.01),
}


def compute_sampling_log_likelihood_simple(
    logprobs: np.ndarray,
    ranks: np.ndarray,
    params: Dict[str, float]
) -> float:
    """
    Compute the log-likelihood of observing the true tokens given sampling parameters.
    Will treat any token with probability < epsilon as out of distribution.
    
    Uses a Beta distribution prior on the unit interval. Token probabilities are computed
    via temperature-scaled softmax, then the true token's interval probability is computed
    using the Beta CDF.
    
    Args:
        logprobs: Array of shape (n_tokens, n_alternatives) with log probabilities.
                  May contain NaN for padding.
        ranks: Array of shape (n_tokens,) with rank of true token, or -1 if OOD.
        params: Dict with parameter values. Required keys:
            - temperature: Temperature for softmax (must be > 0)
            - alpha: Beta distribution alpha parameter (must be > 0)
            - beta: Beta distribution beta parameter (must be > 0)
            - min_p: Minimum probability cutoff (default: 0.05)
            - epsilon: Minimum likelihood for OOD or tiny probability events
            
    Returns:
        - Average log-likelihood per token (to maximize).
        - average log-likelihood in distribution token
        - number of out of distribution tokens
        
    Example:
        >>> logprobs, ranks, _ = load_logprobs_npz('data.npz')
        >>> params = {'temperature': 0.8, 'alpha': 2.0, 'beta': 2.0, 'min_p': 0.05, 'epsilon': 1e-2}
        >>> avg_ll = compute_sampling_log_likelihood(logprobs, ranks, params)
    """
    temperature = params.get('temperature', 1.0)
    alpha = params.get('alpha', 1.0)
    beta = params.get('beta', 1.0)
    min_p = params.get('min_p', 0.05)
    epsilon = params.get('epsilon', 1e-2)
    
    if temperature <= 0 or alpha <= 0 or beta <= 0:
        return -np.inf
    
    n_tokens = logprobs.shape[0]
    if n_tokens == 0:
        return 0.0
    
    # Compute temperature-scaled softmax probabilities
    # Mask NaN values for computation
    scaled = logprobs / temperature
    
    # For each token, compute softmax over valid alternatives
    max_scaled = np.nanmax(scaled, axis=1, keepdims=True)
    exp_scaled = np.exp(scaled - max_scaled)
    exp_scaled = np.where(np.isnan(exp_scaled), 0, exp_scaled)

    # min-P filtering
    # cutoff of probability of most likely token times min_p. min_p=0 means no effect. 
    min_p_cutoff = np.max(exp_scaled, axis=1, keepdims=True) * min_p
    exp_scaled = np.where(exp_scaled < min_p_cutoff, 0, exp_scaled)

    # normalize to probabilities, i.e., total sum is 1
    probs = exp_scaled / np.sum(exp_scaled, axis=1, keepdims=True)
    
    # Compute cumulative probabilities (interval boundaries)
    cumprobs = np.concatenate([
        np.zeros((n_tokens, 1)),
        np.cumsum(probs, axis=1)
    ], axis=1)
    
    total_log_likelihood = 0.0
    ood_count = 0
    
    for i in range(n_tokens):
        rank = ranks[i]
        
        if rank < 0 or not np.isfinite(max_scaled[i]):
            # out of distribution: use epsilon likelihood
            ood_count += 1
            continue
    
        # Get interval boundaries for the true token
        lower = cumprobs[i, rank]
        upper = cumprobs[i, rank + 1]

        # ensure in [0,1]
        lower = np.clip(lower, 0.0, 1.0)
        upper = np.clip(upper, 0.0, 1.0)
        
        # Compute Beta CDF at interval boundaries
        # P(X <= x) = I_x(alpha, beta) = betainc(alpha, beta, x)
        prob_interval = betainc(alpha, beta, upper) - betainc(alpha, beta, lower)

                
        # Use epsilon for tiny probabilities to avoid log(0)
        if prob_interval < epsilon:
            ood_count += 1
        else:
            total_log_likelihood += np.log(prob_interval)

    avg_ll = ( total_log_likelihood + np.log(epsilon)*ood_count ) / n_tokens
    avg_ll_in_dist = total_log_likelihood / ( n_tokens - ood_count )
    
    return avg_ll, avg_ll_in_dist, ood_count


def compute_sampling_log_likelihood_vectorized(
    logprobs: np.ndarray,
    ranks: np.ndarray,
    params: Dict[str, float]
) -> Tuple[float, float, int]:
    """
    Vectorized version of compute_sampling_log_likelihood for better performance.
    
    Compute the log-likelihood of observing the true tokens given sampling parameters.
    Will treat any token with probability < epsilon as out of distribution.
    
    Uses a Beta distribution prior on the unit interval. Token probabilities are computed
    via temperature-scaled softmax, then the true token's interval probability is computed
    using the Beta CDF.
    
    Args:
        logprobs: Array of shape (n_tokens, n_alternatives) with log probabilities.
                  May contain NaN for padding.
        ranks: Array of shape (n_tokens,) with rank of true token, or -1 if OOD.
        params: Dict with parameter values. Required keys:
            - temperature: Temperature for softmax (must be > 0)
            - alpha: Beta distribution alpha parameter (must be > 0)
            - beta: Beta distribution beta parameter (must be > 0)
            - min_p: Minimum probability cutoff (default: 0.05)
            - epsilon: Minimum likelihood for OOD or tiny probability events
            
    Returns:
        - Average log-likelihood per token (to maximize).
        - average log-likelihood in distribution token
        - number of out of distribution tokens
    """
    temperature = params.get('temperature', 1.0)
    alpha = params.get('alpha', 1.0)
    beta = params.get('beta', 1.0)
    min_p = params.get('min_p', 0.05)
    epsilon = params.get('epsilon', 1e-2)
    
    if temperature <= 0 or alpha <= 0 or beta <= 0:
        return -np.inf, -np.inf, 0
    
    n_tokens = logprobs.shape[0]
    if n_tokens == 0:
        return 0.0, 0.0, 0
    
    # Compute temperature-scaled softmax probabilities
    scaled = logprobs / temperature
    max_scaled = np.nanmax(scaled, axis=1)
    exp_scaled = np.exp(scaled - max_scaled[:, np.newaxis])
    
    # Mask NaN values - use logprobs NaN mask for efficiency
    exp_scaled = np.where(np.isnan(logprobs), 0, exp_scaled)

    # min-P filtering
    max_exp = np.max(exp_scaled, axis=1, keepdims=True)
    min_p_cutoff = max_exp * min_p
    exp_scaled = np.where(exp_scaled < min_p_cutoff, 0, exp_scaled)

    # Normalize to probabilities
    probs_sum = np.sum(exp_scaled, axis=1, keepdims=True)
    probs = exp_scaled / probs_sum
    
    # Cumulative probabilities (interval boundaries)
    # Prepend 0 to create proper interval boundaries: [0, p1, p1+p2, ..., 1]
    cumprobs = np.cumsum(probs, axis=1)
    cumprobs = np.pad(cumprobs, ((0, 0), (1, 0)), mode='constant', constant_values=0)
    
    # Identify valid tokens (not explicitly OOD: rank >= 0 and finite max_scaled)
    valid_mask = (ranks >= 0) & np.isfinite(max_scaled)
    
    # Pre-compute log(epsilon) once
    log_epsilon = np.log(epsilon)
    
    # Count explicitly OOD tokens (invalid rank or non-finite max_scaled)
    n_explicit_ood = np.sum(~valid_mask)
    
    # Get indices and bounds for valid tokens only
    valid_indices = np.where(valid_mask)[0]
    ranks_valid = ranks[valid_mask].astype(np.intp)
    
    # Get lower and upper bounds for true token intervals
    # With cumprobs having shape (n_tokens, vocab_size+1) starting with 0,
    # the interval for rank k is from cumprobs[k] to cumprobs[k+1]
    lower = cumprobs[valid_mask, ranks_valid]
    upper = cumprobs[valid_mask, ranks_valid + 1]
    
    # Clip to [0, 1]
    lower = np.clip(lower, 0.0, 1.0)
    upper = np.clip(upper, 0.0, 1.0)
    
    # Vectorized Beta CDF computation
    upper_cdf = betainc(alpha, beta, upper)
    lower_cdf = betainc(alpha, beta, lower)
    probs = upper_cdf - lower_cdf
    
    # Tokens where probability is below epsilon are also OOD
    epsilon_ood_mask = probs < epsilon
    
    # Count OOD tokens from valid set that fell below epsilon
    n_ood_from_valid = np.sum(epsilon_ood_mask)
    
    # Total OOD count
    n_ood = n_explicit_ood + n_ood_from_valid
    n_valid = n_tokens - n_ood
    
    # Compute log-likelihoods for valid tokens, using floor to avoid log(0)
    # For epsilon-OOD tokens, log(epsilon) will be included via the floor
    log_probs = np.log(np.maximum(probs, epsilon))
    
    # Total log-likelihood = sum of log probs + log(epsilon) for explicit OOD tokens
    # Note: epsilon-OOD tokens already have log(epsilon) in log_probs from the floor
    total_ll = np.sum(log_probs) + n_explicit_ood * log_epsilon
    total_ll_in_dist = total_ll - n_ood * log_epsilon
    
    avg_ll = total_ll / n_tokens
    # avg_ll_in_dist = total_ll / n_valid if n_valid > n_ood_from_valid else -np.inf
    avg_ll_in_dist = total_ll_in_dist  / n_valid if n_valid > 0 else -np.inf
    
    return avg_ll, avg_ll_in_dist, int(n_ood)


def compute_sampling_log_likelihood(
    logprobs: np.ndarray,
    ranks: np.ndarray,
    params: Dict[str, float]
) -> Tuple[float, float, int]:
    return compute_sampling_log_likelihood_vectorized(logprobs, ranks, params)


def optimize_sampling_parameters(
    logprobs: np.ndarray,
    ranks: np.ndarray,
    params_to_optimize: Optional[List[ParamName]] = None,
    fixed_params: Optional[Dict[ParamName, float]] = None,
    initial_values: Optional[Dict[ParamName, float]] = None,
    random_seed: Optional[int] = None,
    n_random_starts: int = 4,
    progress_callback: Optional[Callable[[int, Dict[str, float], float], None]] = None
) -> OptimizationResult:
    """
    Optimize sampling parameters to maximize log-likelihood.
    
    Args:
        logprobs: Array of shape (n_tokens, n_alternatives) with log probabilities.
        ranks: Array of shape (n_tokens,) with rank of true token, or -1 if OOD.
        params_to_optimize: List of parameter names to optimize. If None, optimizes all
                           non-fixed parameters from the registry.
        fixed_params: Dict mapping parameter names to fixed values. These parameters
                     are not optimized but used as-is.
        initial_values: Dict mapping parameter names to initial guesses. Overrides
                       defaults for non-fixed parameters.
        random_seed: Seed for random number generator (for reproducible random starts).
        n_random_starts: Number of random starting points to try (default: 4).
        progress_callback: Optional callback(iteration, current_params, avg_ll) for progress.
        
    Returns:
        OptimizationResult with optimized parameters and statistics.
        
    Example:
        >>> logprobs, ranks, _ = load_logprobs_npz('data.npz')
        >>> result = optimize_sampling_parameters(
        ...     logprobs, ranks,
        ...     params_to_optimize=['temperature', 'alpha', 'beta'],
        ...     fixed_params={'min_p': 0.05}
        ... )
        >>> print(f"Optimal: {result.parameters}, LL={result.log_likelihood:.4f}")
    """
    # Initialize random number generator
    rng = np.random.default_rng(random_seed)
    
    # Set up parameter configurations
    fixed_params = fixed_params or {}
    initial_values = initial_values or {}
    
    # Build list of parameters to work with
    if params_to_optimize is None:
        # Optimize all non-fixed parameters
        params_to_optimize = [name for name in PARAMETER_REGISTRY 
                             if name not in fixed_params]
    
    # Create working copies of parameters
    working_params: Dict[ParamName, OptimizationParameter] = {}
    for name, param in PARAMETER_REGISTRY.items():
        # Create a copy with potential fixed value
        fixed_val = fixed_params.get(name, param.fixed_value)
        working_params[name] = OptimizationParameter(
            name=name,
            bounds=param.bounds,
            default=param.default,
            fixed_value=fixed_val
        )
    
    # Determine which parameters are actually being optimized
    free_params = [name for name in params_to_optimize 
                   if not working_params[name].is_fixed]
    
    if not free_params:
        # All parameters are fixed, just evaluate
        current_params = {name: working_params[name].get_initial_guess() 
                         for name in PARAMETER_REGISTRY}
        ll, ll_in_dist, n_ood = compute_sampling_log_likelihood(logprobs, ranks, current_params)
        return OptimizationResult(
            parameters=current_params,
            log_likelihood=ll,
            log_likelihood_in_dist=ll_in_dist,
            n_ood_tokens=n_ood,
            n_total_tokens=len(ranks),
            n_iterations=0,
            success=True
        )
    
    # Build initial guess and bounds for free parameters
    x0 = []
    bounds = []
    for name in free_params:
        param = working_params[name]
        # Use initial value if provided, else get from parameter (without rng for deterministic first point)
        if name in initial_values:
            init_val = initial_values[name]
        else:
            init_val = param.get_initial_guess()  # No rng = use default value
        x0.append(init_val)
        bounds.append(param.bounds)
    
    x0 = np.array(x0)
    
    iteration_counter = [0]
    
    def build_full_params(free_values: np.ndarray) -> Dict[str, float]:
        """Build full parameter dict from free parameter values."""
        params = {}
        for name in PARAMETER_REGISTRY:
            param = working_params[name]
            if param.is_fixed:
                params[name] = param.fixed_value
            elif name in free_params:
                idx = free_params.index(name)
                params[name] = free_values[idx]
            else:
                params[name] = param.default
        return params
    
    def negative_log_likelihood(free_values: np.ndarray) -> float:
        """Objective function to minimize (negative log-likelihood)."""
        params = build_full_params(free_values)
        
        # Check bounds (small penalty for boundary violations)
        for i, name in enumerate(free_params):
            param = working_params[name]
            val = free_values[i]
            if val < param.bounds[0] or val > param.bounds[1]:
                return 1e10
        
        ll, _, _ = compute_sampling_log_likelihood(logprobs, ranks, params)
        return -ll
    
    def callback(xk: np.ndarray) -> None:
        """Callback for progress reporting after each iteration."""
        iteration_counter[0] += 1
        if progress_callback:
            params = build_full_params(xk)
            ll = -negative_log_likelihood(xk)
            progress_callback(iteration_counter[0], params, ll)
    
    # Generate multiple starting points
    starting_points = [x0]
    
    # Add random starting points
    for _ in range(n_random_starts):
        random_start = np.array([
            working_params[name].get_initial_guess(rng) 
            for name in free_params
        ])
        starting_points.append(random_start)
    
    # Store all results from all runs to compute variance estimate
    all_results = []
    all_log_likelihoods = []
    
    best_result = None
    best_ll = -np.inf
    
    for start_idx, start in enumerate(starting_points):
        try:
            iteration_counter[0] = 0
            if progress_callback:
                params_str = ", ".join(f"{n}={v:.2f}" for n, v in zip(free_params, start))
                print(f"\nStarting point {start_idx + 1}/{len(starting_points)}: {params_str}")
            
            result = optimize.minimize(
                negative_log_likelihood,
                x0=start,
                method='L-BFGS-B',
                bounds=bounds,
                callback=callback,
                options={'maxiter': 1000}
            )
            
            if result.success:
                ll = -result.fun
                all_results.append((result, ll))
                all_log_likelihoods.append(ll)
                if ll > best_ll:
                    best_ll = ll
                    best_result = result
        except Exception:
            continue
    
    # Calculate variance estimate: discard worst, take difference between best and second-best
    variance_estimate = None
    if len(all_log_likelihoods) >= 2:
        # Sort log-likelihoods in descending order (best first)
        sorted_lls = sorted(all_log_likelihoods, reverse=True)
        # Best is at index 0, worst is at index -1
        # Discard the worst (last element), then difference between best and now-worst (second-to-last)
        best_ll_value = sorted_lls[0]
        now_worst_ll_value = sorted_lls[-2]  # Second-worst (worst after discarding actual worst)
        variance_estimate = best_ll_value - now_worst_ll_value
    elif len(all_log_likelihoods) == 1:
        # Only one successful run, no variance estimate possible
        variance_estimate = 0.0
    
    if best_result is None:
        warnings.warn("Optimization failed to converge. Returning initial guess.")
        final_params = build_full_params(x0)
        ll, ll_in_dist, n_ood = compute_sampling_log_likelihood(logprobs, ranks, final_params)
        return OptimizationResult(
            parameters=final_params,
            log_likelihood=ll,
            log_likelihood_in_dist=ll_in_dist,
            n_ood_tokens=n_ood,
            n_total_tokens=len(ranks),
            n_iterations=0,
            success=False,
            variance_estimate=variance_estimate
        )
    
    final_params = build_full_params(best_result.x)
    ll, ll_in_dist, n_ood = compute_sampling_log_likelihood(logprobs, ranks, final_params)
    
    return OptimizationResult(
        parameters=final_params,
        log_likelihood=ll,
        log_likelihood_in_dist=ll_in_dist,
        n_ood_tokens=n_ood,
        n_total_tokens=len(ranks),
        n_iterations=iteration_counter[0],
        success=True,
        variance_estimate=variance_estimate
    )
