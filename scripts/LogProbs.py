from typing import List, Optional, Tuple, Dict, Any, Callable
from dataclasses import dataclass, asdict
import os
import json
import time
import logging
import numpy as np
from datetime import datetime

from src.LLMUtils.base import LLMGenerator, GenerationWithLogProbs
from src.LLMUtils.settings import LLMSettings

logger = logging.getLogger(__name__)

# Import fallback functions for providers without native compute_logprobs
from scripts.LogProbsFallback import (
    compute_logprobs_fallback
)


# =============================================================================
# Metadata Classes
# =============================================================================

@dataclass
class LogProbsMetadata:
    """Metadata for computed logprobs."""
    model_name: str
    dataset_name: str
    dataset_path: str
    n_samples: int
    n_tokens: int
    created_at: str
    compute_time_seconds: float
    tokens_per_second: float
    dataset_metadata: Optional[Dict[str, Any]] = None


# =============================================================================
# Progress Reporting
# =============================================================================

class ProgressCallback:
    """Simple progress reporter for optimization."""
    def __init__(self, name: str = "Optimization"):
        self.name = name
        self.iteration = 0
        self.best_value = float('inf')
        
    def __call__(self, xk):
        self.iteration += 1
        # xk contains current params: [temperature, alpha, beta]
        temp, alpha, beta = xk
        print(f"\r{self.name} - Iter {self.iteration}: T={temp:.4f}, α={alpha:.4f}, β={beta:.4f}",
              end='', flush=True)
        
    def finish(self, message: str = ""):
        print(f"\n{self.name} - {message}" if message else "")


# =============================================================================
# NPZ Storage with Metadata
# =============================================================================

def save_logprobs_npz(
    logprobs: GenerationWithLogProbs,
    path: str,
    metadata: Optional[LogProbsMetadata] = None
) -> None:
    """
    Save logprobs to a compressed NumPy NPZ file with optional metadata.
    
    Stores logprobs as a 2D float32 array [num_tokens, max_alternatives]
    and ranks as a 1D int16 array. Uses NaN padding for tokens with fewer
    alternatives than the maximum.
    
    Args:
        logprobs: GenerationWithLogProbs object to save
        path: Output file path (should end in .npz)
        metadata: Optional metadata to save alongside logprobs
    
    Example:
        >>> save_logprobs_npz(combined_logprobs, 'output.npz', metadata)
        >>> # Load for analysis:
        >>> logprobs, ranks, metadata = load_logprobs_npz('output.npz')
    """
    # Ensure output directory exists
    output_dir = os.path.dirname(path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    if not logprobs.tokens:
        # Handle empty case
        np.savez_compressed(path, logprobs=np.array([]), ranks=np.array([]))
        if metadata:
            _save_metadata_json(path, metadata)
        return
    
    n_tokens = len(logprobs.tokens)
    n_alts = max(len(t.top_alternatives) for t in logprobs.tokens)
    
    # float32 is sufficient precision for logprobs (-10 to 0 typical range)
    logprob_array = np.full((n_tokens, n_alts), np.nan, dtype=np.float32)
    ranks = np.full(n_tokens, -1, dtype=np.int16)
    
    for i, token in enumerate(logprobs.tokens):
        for j, alt in enumerate(token.top_alternatives):
            logprob_array[i, j] = alt.logprob
        ranks[i] = token.generated_rank if token.generated_rank is not None else -1
    
    np.savez_compressed(path, logprobs=logprob_array, ranks=ranks)
    
    # Save metadata as companion JSON file
    if metadata:
        _save_metadata_json(path, metadata)


def _save_metadata_json(npz_path: str, metadata: LogProbsMetadata) -> None:
    """Save metadata to a JSON file alongside the NPZ file."""
    json_path = npz_path.replace('.npz', '_metadata.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(asdict(metadata), f, indent=2)


def load_logprobs_npz(path: str) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
    """
    Load logprobs from a NumPy NPZ file with optional metadata.
    
    Args:
        path: Path to the .npz file
        
    Returns:
        Tuple of (logprobs_array, ranks_array, metadata_dict) where:
        - logprobs_array: float32 array of shape (n_tokens, n_alternatives)
        - ranks_array: int16 array of shape (n_tokens,), -1 if true token not in alts
        - metadata_dict: Dictionary with metadata, or None if no metadata file exists
    """
    with np.load(path) as data:
        logprobs = data['logprobs']
        ranks = data['ranks']
    
    # Try to load metadata
    json_path = path.replace('.npz', '_metadata.json')
    metadata = None
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    
    return logprobs, ranks, metadata


def generate_output_filename(dataset_name: str, model_name: str) -> str:
    """
    Generate an output filename from dataset and model metadata.
    
    Args:
        dataset_name: Name of the dataset
        model_name: Name of the model
        
    Returns:
        A filename (without extension) in the format: {dataset_name}_{model_name}_logprobs
    """
    # Sanitize model name: replace path separators and problematic characters
    model_suffix = model_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
    # Remove any double underscores
    while "__" in model_suffix:
        model_suffix = model_suffix.replace("__", "_")
    # Remove leading/trailing underscores
    model_suffix = model_suffix.strip("_")
    
    # Sanitize dataset name similarly
    dataset_suffix = dataset_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
    while "__" in dataset_suffix:
        dataset_suffix = dataset_suffix.replace("__", "_")
    dataset_suffix = dataset_suffix.strip("_")
    
    return f"{dataset_suffix}_{model_suffix}_logprobs"


# =============================================================================
# Dataset Processing
# =============================================================================

def load_prepared_dataset(dataset_dir: str) -> Tuple[Dict[str, Any], List[Tuple[str, str]]]:
    """
    Load a prepared dataset from a directory.
    
    Args:
        dataset_dir: Path to the prepared dataset directory (containing metadata.json
                     and prefix/continuation file pairs)
        
    Returns:
        Tuple of (metadata_dict, list of (prefix, continuation) tuples)
        
    Raises:
        FileNotFoundError: If metadata.json or data files are missing
        ValueError: If dataset format is invalid
    """
    # Load metadata
    metadata_path = os.path.join(dataset_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"metadata.json not found in {dataset_dir}")
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    # Load prefix/continuation pairs
    pairs = []
    i = 0
    while True:
        prefix_path = os.path.join(dataset_dir, f"{i:04d}_prefix.txt")
        continuation_path = os.path.join(dataset_dir, f"{i:04d}_continuation.txt")
        
        if not os.path.exists(prefix_path) or not os.path.exists(continuation_path):
            break
        
        with open(prefix_path, 'r', encoding='utf-8') as f:
            prefix = f.read()
        
        with open(continuation_path, 'r', encoding='utf-8') as f:
            continuation = f.read()
        
        pairs.append((prefix, continuation))
        i += 1
    
    if len(pairs) == 0:
        raise ValueError(f"No data files found in {dataset_dir}")
    
    return metadata, pairs


def compute_text_logprobs_with_retry(
    prefix: str,
    continuation: str,
    generator: LLMGenerator,
    logprobs_top_k_alternatives: int,
    max_retries: int = 3
) -> Tuple[Optional[GenerationWithLogProbs], Optional[dict]]:
    """
    Wrapper for compute_text_logprobs with automatic retry on transient failures.
    
    Uses exponential backoff with delays based on the generator's timeout setting:
    - base_delay = timeout / 2
    - max_delay = timeout * 4
    
    Args:
        prefix: The prefix text (not included in logprobs)
        continuation: The continuation text to compute logprobs for
        generator: LLM generator to use
        logprobs_top_k_alternatives: Number of top alternatives per token
        max_retries: Maximum number of retry attempts (default 3)
    
    Returns:
        Tuple of (logprobs, stats) or (None, None) on failure
    """
    # Calculate delays based on generator's timeout
    timeout = generator.default_settings.timeout
    base_delay = timeout / 2.0
    max_delay = timeout * 4.0
    
    for attempt in range(max_retries + 1):
        logprobs, stats = compute_text_logprobs(
            prefix, continuation, generator, logprobs_top_k_alternatives
        )
        
        if logprobs is not None:
            if attempt > 0:
                logger.info(f"compute_text_logprobs succeeded on attempt {attempt + 1}")
            return logprobs, stats
        
        # Failed - check if we should retry
        if attempt < max_retries:
            delay = min(base_delay * (2 ** attempt), max_delay)
            logger.warning(
                f"compute_text_logprobs returned None (attempt {attempt + 1}/{max_retries + 1}), "
                f"retrying in {delay:.1f}s. Error: {generator.error}"
            )
            time.sleep(delay)
        else:
            logger.error(
                f"compute_text_logprobs failed after {max_retries + 1} attempts. "
                f"Last error: {generator.error}"
            )
    
    return None, None


def compute_text_logprobs(
    prefix: str,
    continuation: str,
    generator: LLMGenerator,
    logprobs_top_k_alternatives: int
) -> Tuple[Optional[GenerationWithLogProbs], Optional[dict]]:
    """
    Efficient logprob computation using LlamaCPP's compute_logprobs method.
    
    This uses a single API call with grammar-constrained generation to compute
    all logprobs at once, which is much faster than the token-by-token approach.
    
    Note: This function does not retry on failure. Use compute_text_logprobs_with_retry
    for automatic retry with exponential backoff.
    """
    if not hasattr(generator, 'compute_logprobs'):
        return compute_logprobs_fallback(prefix, continuation, generator, logprobs_top_k_alternatives)

    compute_start = time.perf_counter()

    logprobs = generator.compute_logprobs(
        prompt=prefix,
        text=continuation,
        logprobs_top_k_alternatives=logprobs_top_k_alternatives
    )
    
    compute_time = time.perf_counter() - compute_start
    
    if logprobs is None or not logprobs.tokens:
        return None, None
    
    n_tokens = len(logprobs.tokens)
    stats = {
        "text_length": len(prefix) + len(continuation),
        "text_token_count": n_tokens,
        "prefix_token_count": 0,  # Not separately tracked in efficient mode
        "continuation_token_count": n_tokens,
        "tokenize_time": 0.0,  # Not separately tracked in efficient mode
        "logprob_time": compute_time,
        "tokens_per_second": n_tokens / compute_time if compute_time > 0 else 0,
        "logprobs_per_second": n_tokens / compute_time if compute_time > 0 else 0
    }
    
    return logprobs, stats


def compute_dataset_logprobs(
    dataset_dir: str,
    generator: LLMGenerator,
    logprobs_top_k_alternatives: int,
    model_name: str,
    output_path: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None
) -> Tuple[Optional[GenerationWithLogProbs], Optional[LogProbsMetadata]]:
    """
    Compute logprobs for all samples in a prepared dataset.
    
    Args:
        dataset_dir: Path to the prepared dataset directory
        generator: LLM generator to use
        model_name: Name of the model (for metadata)
        output_path: Optional path to save the logprobs (without .npz extension)
        settings: Optional LLM settings
        progress_callback: Optional callback(current, total) for progress reporting
        
    Returns:
        Tuple of (combined_logprobs, metadata) or (None, None) on failure
    """
    # Load the prepared dataset
    try:
        dataset_metadata, pairs = load_prepared_dataset(dataset_dir)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading dataset: {e}")
        return None, None
    
    if not pairs:
        return None, None
    
    combined_logprobs = GenerationWithLogProbs("", [])
    total_tokenize_time = 0.0
    total_logprob_time = 0.0
    total_tokens = 0
    total_continuation_tokens = 0
    
    compute_start = time.perf_counter()
    
    for i, (prefix, continuation) in enumerate(pairs):
        logprobs, stats = compute_text_logprobs_with_retry(prefix, continuation, generator, logprobs_top_k_alternatives)
        
        if logprobs is not None and logprobs.tokens:
            combined_logprobs.tokens.extend(logprobs.tokens)
            combined_logprobs.text += logprobs.text
        
        if stats is not None:
            total_tokenize_time += stats.get('tokenize_time', 0)
            total_logprob_time += stats.get('logprob_time', 0)
            total_tokens += stats.get('text_token_count', 0)
            total_continuation_tokens += stats.get('continuation_token_count', 0)
        
        if progress_callback:
            progress_callback(i + 1, len(pairs))
    
    compute_time = time.perf_counter() - compute_start
    
    # Create metadata
    metadata = LogProbsMetadata(
        model_name=model_name,
        dataset_name=dataset_metadata.get('dataset_name', os.path.basename(dataset_dir)),
        dataset_path=dataset_dir,
        n_samples=len(pairs),
        n_tokens=len(combined_logprobs.tokens),
        created_at=datetime.now().isoformat(),
        compute_time_seconds=compute_time,
        tokens_per_second=total_continuation_tokens / compute_time if compute_time > 0 else 0,
        dataset_metadata=dataset_metadata
    )
    
    # Save if output path provided
    if output_path and combined_logprobs.tokens:
        npz_path = output_path if output_path.endswith('.npz') else output_path + '.npz'
        save_logprobs_npz(combined_logprobs, npz_path, metadata)
    
    stats_dict = {
        "file_count": len(pairs),
        "total_tokens": total_tokens,
        "continuation_tokens": total_continuation_tokens,
        "tokenize_time": total_tokenize_time,
        "logprob_time": total_logprob_time,
        "total_time": compute_time,
        "tokens_per_second": total_tokens / total_tokenize_time if total_tokenize_time > 0 else 0,
        "logprobs_per_second": total_continuation_tokens / total_logprob_time if total_logprob_time > 0 else 0
    }
    
    return combined_logprobs if combined_logprobs.tokens else None, metadata


# =============================================================================
# CLI Interface
# =============================================================================

if __name__ == "__main__":
    import argparse
    import sys
    
    from src.LLMUtils import LLMLlamaCpp, create_llamacpp_settings, LLMSettings, ProviderSettings
    
    def parse_args():
        """Parse command line arguments."""
        parser = argparse.ArgumentParser(
            description="Compute log probabilities for text datasets using LLM generators.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  python -m scripts.LogProbs --dataset_dir datasets/wiki
  python -m scripts.LogProbs --dataset_dir datasets/wiki --output_dir results
  python -m scripts.LogProbs --dataset_dir datasets/wiki --model "Llama-3-8B"
            """
        )
        
        parser.add_argument(
            "--dataset_dir",
            type=str,
            required=True,
            help="Path to the prepared dataset directory (required)"
        )
        
        parser.add_argument(
            "--output_dir",
            type=str,
            default=None,
            help="Output directory for logprobs files. Filenames are auto-generated from metadata (dataset_name_model_name.npz). If not specified, uses dataset_dir"
        )
        
        parser.add_argument(
            "--model",
            type=str,
            default=None,
            help="Model identifier for provider settings and metadata (default: use default model, read from provider after generation)"
        )
        
        parser.add_argument(
            "--generator",
            type=str,
            choices=["llamacpp", "kobold", "openai", "test"],
            default="llamacpp",
            help="LLM generator to use (default: llamacpp)"
        )
        
        parser.add_argument(
            "--base_url",
            type=str,
            default=None,
            help="Base URL for the LLM provider (e.g., http://localhost:8080 for llamacpp)"
        )
        
        parser.add_argument(
            "--endpoint",
            type=str,
            default=None,
            help="API endpoint path (e.g., /completion for llamacpp)"
        )
        
        parser.add_argument(
            "--logprobs_top_k",
            type=int,
            default=100,
            help="Number of top alternatives to include in logprobs (default: 100)"
        )
        
        parser.add_argument(
            "--timeout",
            type=int,
            default=180,
            help="Timeout in seconds for API requests (default: 180)"
        )
        
        parser.add_argument(
            "--all_models",
            action="store_true",
            help="Compute logprobs for all available models (only works with llamacpp generator)"
        )
        
        return parser.parse_args()
    
    def create_generator(generator_type: str, base_url: Optional[str], endpoint: Optional[str], timeout: int, model: Optional[str] = None) -> LLMGenerator:
        """Create an LLM generator based on the specified type."""
        from src.LLMUtils import LLMKobold, LLMOpenAI, LLMTest
        from src.LLMUtils import create_kobold_settings, create_openai_settings, create_test_settings
        
        if generator_type == "llamacpp":
            provider_settings = create_llamacpp_settings(
                base_url=base_url or "http://localhost:8080",
                endpoint=endpoint or "/completion",
                timeout=timeout,
                model=model or ""
            )
            return LLMLlamaCpp(provider_settings=provider_settings)
        elif generator_type == "kobold":
            provider_settings = create_kobold_settings(
                base_url=base_url or "http://localhost:5001",
                endpoint=endpoint or "/api/v1/generate",
                timeout=timeout
            )
            return LLMKobold(provider_settings=provider_settings)
        elif generator_type == "openai":
            provider_settings = create_openai_settings(
                base_url=base_url,
                endpoint=endpoint,
                timeout=timeout,
                model=model
            )
            return LLMOpenAI(provider_settings=provider_settings)
        elif generator_type == "test":
            provider_settings = create_test_settings(timeout=timeout)
            return LLMTest(provider_settings=provider_settings)
        else:
            raise ValueError(f"Unknown generator type: {generator_type}")
    
    def compute_logprobs_for_model(
        generator: LLMGenerator,
        model_name: str,
        args,
        output_path: str
    ) -> Tuple[Optional[GenerationWithLogProbs], Optional[LogProbsMetadata]]:
        """Compute logprobs for a single model."""
        print(f"\nComputing logprobs for dataset: {args.dataset_dir}")
        print(f"Model name: {model_name}")
        print(f"Output path: {output_path}.npz")
        print(f"Top-k alternatives: {args.logprobs_top_k}")
        
        # Progress callback with remaining time estimation
        class ProgressCallbackWithETA:
            def __init__(self):
                self.start_time = None
                self.current = 0
                self.total = 0
            
            def __call__(self, current: int, total: int):
                import time
                if self.start_time is None:
                    self.start_time = time.perf_counter()
                    self.total = total
                self.current = current
                
                elapsed = time.perf_counter() - self.start_time
                avg_time = elapsed / current if current > 0 else 0
                remaining_samples = total - current
                estimated_remaining = avg_time * remaining_samples
                
                # Format time as HH:MM:SS or MM:SS
                def format_time(seconds):
                    if seconds < 0 or seconds == float('inf'):
                        return "--:--"
                    hours = int(seconds // 3600)
                    minutes = int((seconds % 3600) // 60)
                    secs = int(seconds % 60)
                    if hours > 0:
                        return f"{hours:d}:{minutes:02d}:{secs:02d}"
                    return f"{minutes:d}:{secs:02d}"
                
                # Show '?' for ETA when average is 0 (no data yet)
                if avg_time == 0:
                    eta_str = "?"
                else:
                    eta_str = format_time(estimated_remaining)
                elapsed_str = format_time(elapsed)
                
                print(f"\rProcessing sample {current}/{total} | Elapsed: {elapsed_str} | ETA: {eta_str}", end="", flush=True)
        
        progress_callback = ProgressCallbackWithETA()
        
        # Compute logprobs
        logprobs, metadata = compute_dataset_logprobs(
            dataset_dir=args.dataset_dir,
            generator=generator,
            logprobs_top_k_alternatives=args.logprobs_top_k,
            model_name=model_name,
            output_path=output_path,
            progress_callback=progress_callback
        )
        
        print()  # New line after progress
        
        return logprobs, metadata
    
    def main():
        """Main entry point for CLI."""
        args = parse_args()
        
        # Validate dataset directory exists
        if not os.path.exists(args.dataset_dir):
            print(f"Error: Dataset directory not found: {args.dataset_dir}")
            sys.exit(1)
        
        # Handle --all_models flag
        if args.all_models:
            if args.generator != "llamacpp":
                print("Error: --all_models flag is only supported for llamacpp generator")
                sys.exit(1)
            
            # Create generator to discover available models
            print(f"Creating {args.generator} generator to discover available models...")
            generator = create_generator(args.generator, args.base_url, args.endpoint, args.timeout, args.model)
            
            # Get available models
            available_models = generator.get_available_models()
            if not available_models:
                print("Error: No available models found")
                sys.exit(1)
            
            print(f"Found {len(available_models)} available models: {available_models}")
            
            # Process each model
            results = []
            for model_id in available_models:
                print(f"\n{'='*60}")
                print(f"Processing model: {model_id}")
                print(f"{'='*60}")
                
                # Create a new generator with the model set in provider settings
                model_generator = create_generator(args.generator, args.base_url, args.endpoint, args.timeout, model_id)
                
                # Determine output directory and generate filename from metadata
                output_dir = args.output_dir if args.output_dir else args.dataset_dir
                dataset_name = os.path.basename(args.dataset_dir)
                filename = generate_output_filename(dataset_name, model_id)
                output_path = os.path.join(output_dir, filename)
                
                # Compute logprobs for this model
                logprobs, metadata = compute_logprobs_for_model(
                    generator=model_generator,
                    model_name=model_id,
                    args=args,
                    output_path=output_path
                )
                
                if logprobs is None:
                    print(f"Error: Failed to compute logprobs for model {model_id}")
                    results.append((model_id, None, None))
                else:
                    print(f"\nComputed logprobs for {metadata.n_tokens} tokens from {metadata.n_samples} samples")
                    print(f"Compute time: {metadata.compute_time_seconds:.2f}s ({metadata.tokens_per_second:.1f} tokens/sec)")
                    print(f"Results saved to: {output_path}.npz")
                    results.append((model_id, metadata.n_tokens, metadata.compute_time_seconds))
            
            # Summary
            print(f"\n{'='*60}")
            print("Summary of all models:")
            print(f"{'='*60}")
            for model_id, n_tokens, compute_time in results:
                if n_tokens is not None:
                    print(f"  {model_id}: {n_tokens} tokens in {compute_time:.2f}s")
                else:
                    print(f"  {model_id}: FAILED")
            
            return
        
        # Single model processing (original behavior)
        # Create generator
        print(f"Creating {args.generator} generator...")
        generator = create_generator(args.generator, args.base_url, args.endpoint, args.timeout, args.model)
        
        # Determine model name: use provided model, or try to read from provider
        model_name = args.model
        if model_name is None and hasattr(generator, 'get_current_model'):
            model_name = generator.get_current_model()
        if model_name is None:
            model_name = generator.provider_settings.model if hasattr(generator, 'provider_settings') else None
        if model_name is None or model_name == "":
            model_name = "unknown_model"
        
        # Determine output directory and generate filename from metadata
        output_dir = args.output_dir if args.output_dir else args.dataset_dir
        dataset_name = os.path.basename(args.dataset_dir)
        filename = generate_output_filename(dataset_name, model_name)
        output_path = os.path.join(output_dir, filename)
        
        # Compute logprobs
        logprobs, metadata = compute_logprobs_for_model(
            generator=generator,
            model_name=model_name,
            args=args,
            output_path=output_path
        )
        
        if logprobs is None:
            print("Error: Failed to compute logprobs")
            sys.exit(1)
        
        print(f"\nComputed logprobs for {metadata.n_tokens} tokens from {metadata.n_samples} samples")
        print(f"Compute time: {metadata.compute_time_seconds:.2f}s ({metadata.tokens_per_second:.1f} tokens/sec)")
        print(f"Results saved to: {output_path}.npz")
    
    main()

