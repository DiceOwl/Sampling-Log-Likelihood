"""
Dataset loading module for downloading and reading datasets from Hugging Face or local parquet files.

This module provides the DatasetSource configuration class and functions to load
text samples from various sources.
"""
import os
import logging
from typing import Optional, List, Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DatasetSource:
    """
    Configuration for a dataset source.
    
    Supports both Hugging Face datasets and local parquet files.
    """
    name: str                              # Display name for the dataset
    source: str                            # HF dataset name or local file path
    text_key: str = "text"                 # Column containing text content
    config: Optional[str] = None           # HF dataset config/subset (e.g., "wikitext-2-raw-v1")
    split: str = "train"                   # Dataset split to use
    min_length: int = 1000                 # Minimum text length to include
    max_length: int = 200000               # Maximum text length (will truncate)
    source_type: str = "auto"              # "huggingface", "parquet", or "auto" (auto-detect)
    
    def get_source_type(self) -> str:
        """Determine the source type (parquet vs HuggingFace)."""
        if self.source_type != "auto":
            return self.source_type
        
        # Auto-detect: if source is a local file path that exists, treat as parquet
        if os.path.exists(self.source):
            return "parquet"
        
        # Otherwise, treat as Hugging Face dataset
        return "huggingface"
    
    @classmethod
    def from_parquet(
        cls, 
        path: str, 
        name: Optional[str] = None, 
        text_key: str = "text",
        split: str = "train",
        min_length: int = 1000,
        max_length: int = 200000
    ) -> "DatasetSource":
        """
        Convenience constructor for local parquet files.
        
        Args:
            path: Path to the parquet file or directory
            name: Display name (defaults to filename without extension)
            text_key: Column containing text content
            split: Split name (for metadata purposes)
            min_length: Minimum text length
            max_length: Maximum text length
            
        Returns:
            DatasetSource configured for the parquet file
        """
        if name is None:
            name = os.path.splitext(os.path.basename(path))[0]
        
        return cls(
            name=name,
            source=path,
            text_key=text_key,
            split=split,
            min_length=min_length,
            max_length=max_length,
            source_type="parquet"
        )
    
    @classmethod
    def from_huggingface(
        cls,
        dataset_name: str,
        name: Optional[str] = None,
        config: Optional[str] = None,
        split: str = "train",
        text_key: str = "text",
        min_length: int = 1000,
        max_length: int = 200000
    ) -> "DatasetSource":
        """
        Convenience constructor for Hugging Face datasets.
        
        Args:
            dataset_name: Hugging Face dataset name (e.g., "wikitext")
            name: Display name (defaults to dataset_name)
            config: Dataset config/subset (e.g., "wikitext-2-raw-v1")
            split: Dataset split
            text_key: Column containing text content
            min_length: Minimum text length
            max_length: Maximum text length
            
        Returns:
            DatasetSource configured for the Hugging Face dataset
        """
        return cls(
            name=name or dataset_name.split("/")[-1],
            source=dataset_name,
            text_key=text_key,
            config=config,
            split=split,
            min_length=min_length,
            max_length=max_length,
            source_type="huggingface"
        )


def _clean_text(text: str, min_length: int, max_length: int) -> Optional[str]:
    """Clean and validate text sample."""
    import re
    
    if not text or not isinstance(text, str):
        return None
    
    # Strip whitespace
    text = text.strip()
    
    # Fix unusual punctuation: remove spaces before punctuation marks
    # Only targets spaces (not newlines) before specific punctuation: ,.;:!?
    text = re.sub(r' +([,.;:!?])', r'\1', text)
    
    # Check length constraints
    if len(text) < min_length:
        return None
    
    # Truncate if too long
    if len(text) > max_length:
        text = text[:max_length]
    
    return text


def load_samples_from_source(
    source: DatasetSource,
    n_samples: int,
    seed: int = 42,
    use_streaming: bool = True,
    buffer_size: int = 1000,
    progress_callback: Optional[Callable[[int, int], None]] = None
) -> List[str]:
    """
    Load samples from a dataset source (Hugging Face or local parquet).
    
    Args:
        source: DatasetSource configuration
        n_samples: Number of samples to load
        seed: Random seed for shuffling
        use_streaming: Whether to use streaming mode (for large datasets)
        buffer_size: Buffer size for shuffling in streaming mode
        progress_callback: Optional callback(current, total) for progress reporting
        
    Returns:
        List of text samples
        
    Example:
        >>> source = DatasetSource.from_huggingface("wikitext", config="wikitext-2-raw-v1")
        >>> samples = load_samples_from_source(source, n_samples=50)
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed. Run: pip install datasets")
        raise
    
    texts = []
    source_type = source.get_source_type()
    
    try:
        if source_type == "parquet":
            logger.info(f"Loading parquet file: {source.source}")
            
            # Load parquet file using datasets library
            ds = load_dataset(
                "parquet",
                data_files=source.source,
                split=source.split,
                streaming=use_streaming
            )
        else:
            # Hugging Face dataset
            logger.info(f"Loading HuggingFace dataset: {source.source}" + 
                       (f" ({source.config})" if source.config else ""))
            
            ds = load_dataset(
                source.source,
                source.config,
                split=source.split,
                streaming=use_streaming
            )
        
        # Shuffle with seed for random sampling
        if use_streaming:
            ds = ds.shuffle(seed=seed, buffer_size=buffer_size)
        else:
            ds = ds.shuffle(seed=seed)
        
        for i, sample in enumerate(ds):
            if len(texts) >= n_samples:
                break
            
            # Extract text
            text = sample.get(source.text_key)
            if text is None:
                # Try common alternatives
                for key in ['text', 'content', 'code', 'sentence', 'document']:
                    if key in sample:
                        text = sample[key]
                        break
            
            if text:
                cleaned = _clean_text(text, source.min_length, source.max_length)
            
                if cleaned:
                    texts.append(cleaned)
                    
                    if progress_callback:
                        progress_callback(len(texts), n_samples)
                    
                    if len(texts) % 10 == 0:
                        logger.info(f"  Loaded {len(texts)}/{n_samples} samples")
        
        logger.info(f"Successfully loaded {len(texts)} samples from {source.source}")
        
    except Exception as e:
        logger.error(f"Failed to load {source.source}: {e}")
        raise
    
    return texts
