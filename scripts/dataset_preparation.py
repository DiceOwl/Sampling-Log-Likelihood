"""
Dataset preparation module for creating prefix/continuation file pairs for logprob analysis.

This module provides functions to split text samples into prefix and continuation pairs
and save them to disk for later analysis.
"""
import os
import json
import logging
import random
from typing import Optional, List, Dict, Callable, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

from scripts.dataset_loader import DatasetSource, load_samples_from_source

logger = logging.getLogger(__name__)


@dataclass
class DatasetMetadata:
    """Metadata for a prepared dataset."""
    dataset_name: str
    source: str                              # HF dataset name or local path
    source_type: str                         # "huggingface" or "parquet"
    n_samples: int
    split_strategy: str
    min_prefix_chars: int
    min_continuation_chars: int
    created_at: str
    text_key: str = "text"                   # Column used for text content
    config: Optional[str] = None             # HF config if applicable
    split: str = "train"                     # Dataset split used
    seed: int = 42
    use_streaming: bool = True
    buffer_size: int = 1000
    total_prefix_chars: int = 0
    total_continuation_chars: int = 0
    max_prefix_chars: Optional[int] = None   # Maximum characters for prefix (None = unlimited)
    max_continuation_chars: Optional[int] = None  # Maximum characters for continuation (None = unlimited)


@dataclass
class SplitCandidate:
    """Represents a potential split position in text."""
    position: int           # Where the split occurs (end of prefix)
    split_type: str         # 'sentence', 'paragraph', 'fallback'


@dataclass
class SplitText:
    """Result of splitting text into prefix and continuation."""
    prefix: str
    continuation: str
    split_position: int
    split_type: str  # 'sentence', 'paragraph', 'fallback'


def find_all_split_candidates(
    text: str,
    min_prefix_chars: int = 10,
    min_continuation_chars: int = 10,
    prefer_sentence: bool = True,
    max_prefix_chars: Optional[int] = None,
    max_continuation_chars: Optional[int] = None
) -> List[SplitCandidate]:
    """
    Find all valid split candidates in the text.
    
    Args:
        text: Text to analyze for split points
        min_prefix_chars: Minimum characters for the prefix
        min_continuation_chars: Minimum characters for the continuation
        prefer_sentence: If True, only return sentence boundaries; otherwise include all types
        max_prefix_chars: Maximum characters for the prefix (None = unlimited)
        max_continuation_chars: Maximum characters for the continuation (None = unlimited)
        
    Returns:
        List of SplitCandidate objects representing valid split positions
    """
    if len(text) < min_prefix_chars + min_continuation_chars:
        return []
    
    candidates = []
    search_start = min_prefix_chars
    search_end = len(text) - min_continuation_chars - 1
    
    # Find sentence boundaries (., !, ?) followed by space or newline
    if prefer_sentence:
        for i in range(search_start, search_end):
            if text[i] in '.!?':
                # Check if followed by space, newline or end (sentence boundary)
                if text[i + 1] == ' ' or text[i + 1] == '\n':
                    candidates.append(SplitCandidate(
                        position=i+1,
                        split_type='sentence'
                    ))
    
    # Find paragraph boundaries (double newline)
    for i in range(search_start, search_end - 1):
        if text[i:i+2] == '\n\n':
            candidates.append(SplitCandidate(
                position=i+2,
                split_type='paragraph'
            ))
    
    # Find space boundaries (fallback)
    for i in range(search_start, search_end):
        if text[i] == ' ':
            candidates.append(SplitCandidate(
                position=i+1,
                split_type='fallback'
            ))
    
    return candidates


def apply_max_limits(
    text: str,
    split_position: int,
    max_prefix_chars: Optional[int] = None,
    max_continuation_chars: Optional[int] = None
) -> Tuple[str, str]:
    """
    Apply max character limits to prefix and continuation at the given split position.
    
    Given a text and a split position, this function returns the properly truncated
    prefix and continuation based on the max limits. The prefix is truncated from
    the end (keeping the beginning), and continuation is truncated from the end.
    
    Args:
        text: The original text
        split_position: Where the split occurs (end of prefix/start of continuation)
        max_prefix_chars: Maximum characters for prefix (None = unlimited)
        max_continuation_chars: Maximum characters for continuation (None = unlimited)
        
    Returns:
        Tuple of (prefix, continuation) with limits applied
    """
    # Get prefix: last max_prefix_chars characters before split_position
    prefix = text[:split_position]
    if max_prefix_chars is not None and split_position>max_prefix_chars:
        prefix = prefix[-max_prefix_chars:]
    
    # Apply max_continuation_chars - truncate from end if needed
    continuation = text[split_position:]
    if max_continuation_chars is not None and len(continuation) > max_continuation_chars:
        continuation = continuation[:max_continuation_chars]
    
    return prefix, continuation


def split_text_at_boundary(
    text: str,
    min_prefix_chars: int = 10,
    min_continuation_chars: int = 10,
    prefer_sentence: bool = True,
    max_pairs: int = 1,
    seed: Optional[int] = None,
    min_split_distance: Optional[int] = None,
    max_prefix_chars: Optional[int] = None,
    max_continuation_chars: Optional[int] = None
) -> List[SplitText]:
    """
    Split text into prefix and continuation pairs at natural boundaries.
    
    Finds all valid split points in the text and randomly selects up to max_pairs
    of them, ensuring unbiased distribution across the text.
    
    Args:
        text: Text to split
        min_prefix_chars: Minimum characters for the prefix
        min_continuation_chars: Minimum characters for the continuation
        prefer_sentence: If True, prefer sentence boundaries over paragraph/fallback
        max_pairs: Maximum number of split pairs to return (default 1)
        seed: Random seed for reproducible selection (default None)
        min_split_distance: Minimum distance between split positions when selecting
                           multiple pairs. If None, defaults to min_prefix_chars + min_continuation_chars
        max_prefix_chars: Maximum characters for the prefix (None = unlimited)
        max_continuation_chars: Maximum characters for the continuation (None = unlimited)
        
    Returns:
        List of SplitText objects. Empty list if no valid splits possible.
    """
    if len(text) < min_prefix_chars + min_continuation_chars:
        return []
    
    # Find all candidates across the entire text
    # (max_prefix_chars is applied to results, not the search range)
    candidates = find_all_split_candidates(
        text, min_prefix_chars, min_continuation_chars, prefer_sentence,
        max_prefix_chars, max_continuation_chars
    )
    
    if not candidates:
        # Really last resort: create a single fallback split at midpoint
        search_start = min_prefix_chars
        search_end = len(text) - min_continuation_chars
        
        split_pos = (search_start + search_end) // 2
        
        # Apply max limits using the helper function
        prefix, continuation = apply_max_limits(
            text, split_pos, max_prefix_chars, max_continuation_chars
        )
        
        return [SplitText(
            prefix=prefix,
            continuation=continuation,
            split_position=split_pos,
            split_type='fallback'
        )]
    
    # If only one pair requested, return one random selection
    if max_pairs == 1:
        rng = random.Random(seed)
        candidate = rng.choice(candidates)
        prefix, continuation = apply_max_limits(
            text, candidate.position, max_prefix_chars, max_continuation_chars
        )
        return [SplitText(
            prefix=prefix,
            continuation=continuation,
            split_position=candidate.position,
            split_type=candidate.split_type
        )]
    
    # For multiple pairs, ensure non-overlapping selections
    if min_split_distance is None:
        min_split_distance = min_prefix_chars + min_continuation_chars
    
    rng = random.Random(seed)
    
    # Sort candidates by position for distance checking
    candidates_sorted = sorted(candidates, key=lambda c: c.position)
    
    # Greedy selection with distance constraint
    # Shuffle to avoid bias toward start of text
    selected_candidates = []
    used_positions = []
    
    # Try multiple times to find good non-overlapping selections
    shuffled_candidates = candidates_sorted.copy()
    rng.shuffle(shuffled_candidates)
    
    for candidate in shuffled_candidates:
        # Check if this position is far enough from existing selections
        is_valid = True
        for used_pos in used_positions:
            if abs(candidate.position - used_pos) < min_split_distance:
                is_valid = False
                break
        
        if is_valid:
            selected_candidates.append(candidate)
            used_positions.append(candidate.position)
            
            if len(selected_candidates) >= max_pairs:
                break
    
    # Convert candidates to SplitText objects
    results = []
    for candidate in selected_candidates:
        prefix, continuation = apply_max_limits(
            text, candidate.position, max_prefix_chars, max_continuation_chars
        )
        results.append(SplitText(
            prefix=prefix,
            continuation=continuation,
            split_position=candidate.position,
            split_type=candidate.split_type
        ))
    
    return results


def prepare_dataset(
    source: DatasetSource,
    output_dir: str = "datasets",
    n_samples: int = 50,
    min_prefix_chars: int = 10,
    min_continuation_chars: int = 10,
    split_strategy: str = "sentence",
    seed: int = 42,
    use_streaming: bool = True,
    buffer_size: int = 1000,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    max_prefix_chars: Optional[int] = 500,
    max_continuation_chars: Optional[int] = 250,
    auto_multi_extract: bool = True
) -> str:
    """
    Download and prepare a single dataset for logprob analysis.
    
    Creates prefix/continuation file pairs for each sample, where the continuation
    is the portion of text for which logprobs will be computed.
    
    Args:
        source: DatasetSource configuration (HuggingFace or local parquet)
        output_dir: Directory to save prepared datasets
        n_samples: Number of samples to load
        min_prefix_chars: Minimum characters for prefix portion
        min_continuation_chars: Minimum characters for continuation portion
        split_strategy: How to split text ('sentence', 'paragraph', 'fallback')
        seed: Random seed for shuffling samples and split selection
        use_streaming: Whether to use streaming mode (required for large datasets)
        buffer_size: Buffer size for shuffling in streaming mode
        progress_callback: Optional callback(dataset_name, current, total) for progress
        max_prefix_chars: Maximum characters for prefix portion (None = unlimited)
        max_continuation_chars: Maximum characters for continuation portion (None = unlimited)
        auto_multi_extract: If True and fewer texts are loaded than n_samples, automatically
                          extract multiple pairs from texts to meet the target. (default: True)
        
    Returns:
        Path to the output directory for this dataset
        
    Example:
        >>> source = DatasetSource.from_huggingface("wikitext", config="wikitext-2-raw-v1")
        >>> output_path = prepare_dataset(source, n_samples=50)
    """
    os.makedirs(output_dir, exist_ok=True)
    dataset_dir = os.path.join(output_dir, source.name)
    os.makedirs(dataset_dir, exist_ok=True)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing dataset: {source.name}")
    logger.info(f"Source: {source.source} ({source.get_source_type()})")
    logger.info(f"{'='*60}")
    
    def sample_progress(current, total):
        if progress_callback:
            progress_callback(source.name, current, total)
    
    texts = load_samples_from_source(
        source,
        n_samples,
        seed,
        use_streaming,
        buffer_size,
        sample_progress
    )
    
    extracts_per_sample = 1

    # If we got fewer texts than requested and auto_multi_extract is enabled,
    # calculate how many additional samples we need and adjust extracts_per_sample
    if auto_multi_extract and len(texts) < n_samples and len(texts) > 0:
        extracts_per_sample = n_samples // len(texts)
        if n_samples % len(texts):
            extracts_per_sample += 1
        logger.info(f"Got {len(texts)} texts but need {n_samples} samples. "
                   f"Extracting {extracts_per_sample} "
                   f"pairs from some texts.")
    
    # Split and save to files
    total_prefix_chars = 0
    total_continuation_chars = 0
    saved_count = 0
    
    for i, text in enumerate(texts):
        # Use saved_count as part of seed for reproducible but varied selection
        # saved_count increments with each extraction, ensuring different splits
        # when multiple pairs are extracted from the same text
        sample_seed = seed + saved_count if seed is not None else None
        
        split_results = split_text_at_boundary(
            text,
            min_prefix_chars=min_prefix_chars,
            min_continuation_chars=min_continuation_chars,
            prefer_sentence=(split_strategy == 'sentence'),
            max_pairs=extracts_per_sample,
            seed=sample_seed,
            max_prefix_chars=max_prefix_chars,
            max_continuation_chars=max_continuation_chars
        )
        
        if not split_results:
            logger.warning(f"Sample {i} too short to split, skipping")
            continue
        
        # Save each split pair
        for split_result in split_results:
            # Save prefix
            prefix_path = os.path.join(dataset_dir, f"{saved_count:04d}_prefix.txt")
            with open(prefix_path, 'w', encoding='utf-8') as f:
                f.write(split_result.prefix)
            
            # Save continuation
            continuation_path = os.path.join(dataset_dir, f"{saved_count:04d}_continuation.txt")
            with open(continuation_path, 'w', encoding='utf-8') as f:
                f.write(split_result.continuation)
            
            total_prefix_chars += len(split_result.prefix)
            total_continuation_chars += len(split_result.continuation)
            saved_count += 1
    
    # Save metadata
    metadata = DatasetMetadata(
        dataset_name=source.name,
        source=source.source,
        source_type=source.get_source_type(),
        n_samples=saved_count,
        split_strategy=split_strategy,
        min_prefix_chars=min_prefix_chars,
        min_continuation_chars=min_continuation_chars,
        created_at=datetime.now().isoformat(),
        text_key=source.text_key,
        config=source.config,
        split=source.split,
        seed=seed,
        use_streaming=use_streaming,
        buffer_size=buffer_size,
        total_prefix_chars=total_prefix_chars,
        total_continuation_chars=total_continuation_chars,
        max_prefix_chars=max_prefix_chars,
        max_continuation_chars=max_continuation_chars
    )
    
    metadata_path = os.path.join(dataset_dir, "metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(asdict(metadata), f, indent=2)
    
    logger.info(f"Saved {saved_count} split samples to {dataset_dir}")
    
    return dataset_dir


def prepare_datasets(
    sources: List[DatasetSource],
    output_dir: str = "datasets",
    n_samples_per_dataset: int = 50,
    min_prefix_chars: int = 250,
    min_continuation_chars: int = 50,
    split_strategy: str = "sentence",
    seed: int = 42,
    use_streaming: bool = True,
    buffer_size: int = 1000,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    max_prefix_chars: Optional[int] = 500,
    max_continuation_chars: Optional[int] = 250,
    auto_multi_extract: bool = True
) -> Dict[str, str]:
    """
    Download and prepare multiple datasets for logprob analysis.
    
    Creates prefix/continuation file pairs for each sample, where the continuation
    is the portion of text for which logprobs will be computed.
    
    Args:
        sources: List of DatasetSource configurations (HuggingFace or local parquet)
        output_dir: Directory to save prepared datasets
        n_samples_per_dataset: Number of samples to load per dataset
        min_prefix_chars: Minimum characters for prefix portion
        min_continuation_chars: Minimum characters for continuation portion
        split_strategy: How to split text ('sentence', 'paragraph', 'fallback')
        seed: Random seed for shuffling samples and split selection
        use_streaming: Whether to use streaming mode (required for large datasets)
        buffer_size: Buffer size for shuffling in streaming mode
        progress_callback: Optional callback(dataset_name, current, total) for progress
        auto_multi_extract: If True and fewer texts are loaded than n_samples, automatically
                          extract multiple pairs from texts to meet the target. (default: True)
        
    Returns:
        Dictionary mapping dataset names to their output directories
        
    Example:
        >>> sources = [
        ...     DatasetSource.from_huggingface("wikitext", config="wikitext-2-raw-v1"),
        ...     DatasetSource.from_parquet("data/my_data.parquet")
        ... ]
        >>> dirs = prepare_datasets(sources, n_samples_per_dataset=50)
    """
    os.makedirs(output_dir, exist_ok=True)
    downloaded_dirs = {}
    
    for source in sources:
        try:
            dataset_dir = prepare_dataset(
                source=source,
                output_dir=output_dir,
                n_samples=n_samples_per_dataset,
                min_prefix_chars=min_prefix_chars,
                min_continuation_chars=min_continuation_chars,
                split_strategy=split_strategy,
                seed=seed,
                use_streaming=use_streaming,
                buffer_size=buffer_size,
                progress_callback=progress_callback,
                max_prefix_chars=max_prefix_chars,
                max_continuation_chars=max_continuation_chars,
                auto_multi_extract=auto_multi_extract
            )
            downloaded_dirs[source.name] = dataset_dir
            
        except Exception as e:
            logger.error(f"Failed to process {source.name}: {e}")
            continue
    
    logger.info(f"\n{'='*60}")
    logger.info("Dataset preparation complete!")
    logger.info(f"{'='*60}")
    for name, dir_path in downloaded_dirs.items():
        logger.info(f"  {name}: {dir_path}")
    
    return downloaded_dirs


def load_prepared_dataset(dataset_dir: str) -> Tuple[DatasetMetadata, List[Tuple[str, str]]]:
    """
    Load a prepared dataset from a directory.
    
    Args:
        dataset_dir: Path to the prepared dataset directory
        
    Returns:
        Tuple of (metadata, list of (prefix, continuation) tuples)
        
    Raises:
        FileNotFoundError: If metadata.json or data files are missing
        ValueError: If dataset format is invalid
    """
    # Load metadata
    metadata_path = os.path.join(dataset_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"metadata.json not found in {dataset_dir}")
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata_dict = json.load(f)
    
    metadata = DatasetMetadata(**metadata_dict)
    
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
