"""
Command-line interface for downloading and preparing datasets for logprob analysis.

This module provides the CLI entry point for dataset preparation.
Core logic is imported from dataset_loader.py and dataset_preparation.py.

Usage:
    python -m scripts.download_datasets_cli --help
    python -m scripts.download_datasets_cli --dataset wikitext --config wikitext-2-raw-v1
    python -m scripts.download_datasets_cli --parquet data/my_data.parquet
"""
import argparse
import logging
import sys
from typing import List

from scripts.dataset_loader import DatasetSource
from scripts.dataset_preparation import prepare_datasets, load_prepared_dataset

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Download and prepare datasets for logprob analysis.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download wikitext dataset
  python -m scripts.download_datasets_cli --dataset wikitext --config wikitext-2-raw-v1

  # Download multiple datasets
  python -m scripts.download_datasets_cli --dataset wikitext --config wikitext-2-raw-v1 --dataset tiny_shakespeare

  # Load from local parquet file
  python -m scripts.download_datasets_cli --parquet data/my_data.parquet

  # Custom output directory and sample count
  python -m scripts.download_datasets_cli --dataset wikitext --output ./my_datasets --samples 100
        """
    )
    
    # Dataset sources (mutually exclusive group for simplicity, or allow multiple)
    parser.add_argument(
        "--dataset", "-d",
        action="append",
        dest="datasets",
        metavar="NAME",
        help="Hugging Face dataset name (can be specified multiple times)"
    )
    parser.add_argument(
        "--config", "-c",
        action="append",
        dest="configs",
        metavar="CONFIG",
        help="Dataset config/subset (paired with --dataset order)"
    )
    parser.add_argument(
        "--parquet", "-p",
        action="append",
        dest="parquet_files",
        metavar="PATH",
        help="Path to local parquet file (can be specified multiple times)"
    )
    parser.add_argument(
        "--text-key",
        action="append",
        dest="text_keys",
        metavar="KEY",
        help="Column name for text content (default: 'text')"
    )
    
    # Output options
    parser.add_argument(
        "--output", "-o",
        default="datasets",
        help="Output directory for prepared datasets (default: datasets)"
    )
    parser.add_argument(
        "--samples", "-n",
        type=int,
        default=50,
        help="Number of samples per dataset (default: 50)"
    )
    
    # Split options
    parser.add_argument(
        "--min-prefix",
        type=int,
        default=250,
        help="Minimum characters for prefix (default: 250)"
    )
    parser.add_argument(
        "--min-continuation",
        type=int,
        default=50,
        help="Minimum characters for continuation (default: 50)"
    )
    parser.add_argument(
        "--max-prefix",
        type=int,
        default=1500,
        help="Maximum characters for prefix (default: 1500)"
    )
    parser.add_argument(
        "--max-continuation",
        type=int,
        default=250,
        help="Maximum characters for continuation (default: 250)"
    )
    parser.add_argument(
        "--split-strategy",
        choices=["sentence", "paragraph", "fallback"],
        default="sentence",
        help="Strategy for splitting text (default: sentence)"
    )
    parser.add_argument(
        "--no-auto-multi-extract",
        action="store_true",
        help="Disable automatic extraction of multiple pairs when fewer texts are loaded than requested"
    )
    
    # Other options
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling (default: 42)"
    )
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Disable streaming mode (use for small datasets)"
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=1000,
        help="Buffer size for shuffling in streaming mode (default: 1000)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    return parser.parse_args()


def build_sources(args: argparse.Namespace) -> List[DatasetSource]:
    """Build list of DatasetSource from command-line arguments."""
    sources = []
    
    # Process HuggingFace datasets
    if args.datasets:
        for i, dataset_name in enumerate(args.datasets):
            config = args.configs[i] if args.configs and i < len(args.configs) else None
            text_key = args.text_keys[i] if args.text_keys and i < len(args.text_keys) else "text"
            
            source = DatasetSource.from_huggingface(
                dataset_name=dataset_name,
                config=config,
                text_key=text_key
            )
            sources.append(source)
    
    # Process parquet files
    if args.parquet_files:
        for i, path in enumerate(args.parquet_files):
            text_key = args.text_keys[i] if args.text_keys and i < len(args.text_keys) else "text"
            
            source = DatasetSource.from_parquet(
                path=path,
                text_key=text_key
            )
            sources.append(source)
    
    return sources


def main() -> None:
    """Main entry point for the CLI."""
    args = parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Build sources
    sources = build_sources(args)
    
    if not sources:
        print("Error: No datasets specified. Use --dataset or --parquet.", file=sys.stderr)
        sys.exit(1)
    
    print(f"Preparing {len(sources)} dataset(s)...")
    for source in sources:
        print(f"  - {source.name}: {source.source}")
    
    # Prepare datasets
    dirs = prepare_datasets(
        sources=sources,
        output_dir=args.output,
        n_samples_per_dataset=args.samples,
        min_prefix_chars=args.min_prefix,
        min_continuation_chars=args.min_continuation,
        max_prefix_chars=args.max_prefix,
        max_continuation_chars=args.max_continuation,
        split_strategy=args.split_strategy,
        seed=args.seed,
        use_streaming=not args.no_streaming,
        buffer_size=args.buffer_size,
        auto_multi_extract=not args.no_auto_multi_extract
    )
    
    # Print summary
    print("\n" + "="*60)
    print("Dataset preparation complete!")
    print("="*60)
    
    for name, path in dirs.items():
        try:
            metadata, pairs = load_prepared_dataset(path)
            print(f"\n{name}:")
            print(f"  Path: {path}")
            print(f"  Samples: {len(pairs)}")
            print(f"  Source: {metadata.source} ({metadata.source_type})")
            print(f"  Split strategy: {metadata.split_strategy}")
            if metadata.n_samples > 0:
                print(f"  Avg prefix length: {metadata.total_prefix_chars // metadata.n_samples}")
                print(f"  Avg continuation length: {metadata.total_continuation_chars // metadata.n_samples}")
        except Exception as e:
            print(f"\n{name}: Error loading metadata - {e}")


if __name__ == "__main__":
    main()
