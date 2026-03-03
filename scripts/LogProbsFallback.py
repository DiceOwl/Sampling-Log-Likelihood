"""
Fallback logprob computation for generators without native compute_logprobs support.

This module provides token-by-token logprob computation for LLM providers that
don't have an efficient compute_logprobs method. It uses grammar-constrained
generation to tokenize text, then computes logprobs for each token position
separately.

For LlamaCPP providers, use the efficient compute_logprobs method instead,
which computes all logprobs in a single API call.
"""
from typing import List, Optional, Tuple
import os
import sys
import time

# Import from LLMUtils - handle both relative and absolute imports
_src_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

from LLMUtils.GBNFGrammar import GrammarRule, EscapedString
from LLMUtils.base import LLMGenerator, GenerationWithLogProbs
from LLMUtils.settings import LLMSettings


def text_tokenize(
    text: str,
    generator: LLMGenerator,
    stop_at: Optional[int] = None,
    settings: Optional[LLMSettings] = None
) -> Optional[List[str]]:
    """
    Tokenize text using the LLM generator.
    
    This is a convenience wrapper that uses the native tokenize method when
    available (LlamaCPP), falling back to compute_logprobs or grammar-based
    method otherwise.
    
    Args:
        text: Text to tokenize
        generator: LLM generator to use for tokenization
        stop_at: Optional maximum number of tokens to return
        settings: Optional LLM settings
        
    Returns:
        List of token strings, or None if tokenization failed
    """
    # Use native tokenize method when available (LlamaCPP) - most efficient
    if hasattr(generator, 'tokenize'):
        token_list = generator.tokenize(text)
        
        if token_list is None:
            return None
        
        if stop_at is not None:
            token_list = token_list[:stop_at]
        
        return token_list
    
    # Use compute_logprobs method when available - second most efficient
    if hasattr(generator, 'compute_logprobs'):
        top_k = 1  # We only need the token strings, not alternatives
        generated_text, logprobs_result = generator.compute_logprobs(
            prompt="",
            text=text,
            logprobs_top_k_alternatives=top_k
        )
        
        if logprobs_result is None:
            return None
        
        token_list = [t.generated.token_string for t in logprobs_result.tokens]
        
        if stop_at is not None:
            token_list = token_list[:stop_at]
        
        return token_list
    
    # Fallback to grammar-based tokenization
    return text_tokenize_fallback(text, generator, settings)


def text_tokenize_fallback(
    text: str,
    generator: LLMGenerator,
    settings: Optional[LLMSettings] = None
) -> Optional[List[str]]:
    """
    Tokenize text using the LLM generator via grammar-constrained generation.
    
    This is a fallback method for generators without native compute_logprobs.
    It creates a grammar that forces the model to generate exactly the input text,
    then extracts the tokens from the logprobs.
    
    Args:
        text: Text to tokenize
        generator: LLM generator to use for tokenization
        settings: Optional LLM settings
        
    Returns:
        List of token strings, or None if tokenization failed
    """
    escaped_text = EscapedString(text)
    grammar = GrammarRule(
        name='root',
        definition=f'"{escaped_text}"'
    )
    
    effective_settings = settings or LLMSettings()
    effective_settings = effective_settings.with_overrides(
        max_tokens=len(text) + 1,
        grammar=grammar.to_string()
    )
    
    texts, logprobs_list = generator.generate_with_logprobs(
        prompt="",
        settings=effective_settings
    )
    
    if logprobs_list is None:
        return None
    
    token_list = [p.generated.token_string for p in logprobs_list[0].tokens]
    
    return token_list


def compute_logprobs_fallback(
    prefix: str,
    continuation: str,
    generator: LLMGenerator,
    logprobs_top_k_alternatives: int
) -> Tuple[Optional[GenerationWithLogProbs], Optional[dict]]:
    """
    Compute logprobs for a continuation given a prefix using token-by-token approach.
    
    This is a fallback method for generators without native compute_logprobs.
    It first tokenizes the full text, then computes logprobs for each token
    position in the continuation separately.
    
    Note: This is significantly slower than the efficient method (N API calls
    for N tokens vs 1 API call). Use generator.compute_logprobs() when available.
    
    Args:
        prefix: Text that provides context (no logprobs computed for this)
        continuation: Text for which logprobs will be computed
        generator: LLM generator to use
        settings: Optional LLM settings
        
    Returns:
        Tuple of (GenerationWithLogProbs, stats_dict) or (None, None) on failure
    """
    settings = LLMSettings(logprobs_top_k_alternatives=logprobs_top_k_alternatives)
    # Time the tokenize step
    tokenize_start = time.perf_counter()
    full_text = prefix + continuation
    tokenized = text_tokenize_fallback(full_text, generator, settings)
    tokenize_time = time.perf_counter() - tokenize_start

    if tokenized is None:
        return None, None

    # Find where continuation starts in tokenized text
    prefix_tokens = 0
    accumulated = ""
    for i, tok in enumerate(tokenized):
        accumulated += tok
        if len(accumulated) >= len(prefix):
            prefix_tokens = i + 1
            # Adjust if we've gone past the prefix
            while len(accumulated) > len(prefix) and prefix_tokens > 0:
                prefix_tokens -= 1
                accumulated = accumulated[:-len(tokenized[prefix_tokens])]
            break
    
    # If continuation is empty after prefix
    if prefix_tokens >= len(tokenized):
        return GenerationWithLogProbs("", []), {
            "text_length": len(full_text),
            "text_token_count": len(tokenized),
            "continuation_token_count": 0,
            "tokenize_time": tokenize_time,
            "logprob_time": 0.0,
        }

    step_settings = (settings or LLMSettings()).with_overrides(max_tokens=1)
    logprobs = GenerationWithLogProbs("", [])

    # Time the logprob computation loop
    loop_start = time.perf_counter()
    for i in range(prefix_tokens, len(tokenized)):
        partial_text = "".join(tokenized[:i])
        
        _, step_logprobs = generator.generate_with_logprobs(partial_text, step_settings)
        
        if step_logprobs and step_logprobs[0].tokens:
            logprobs.tokens.append(step_logprobs[0].tokens[0])
            logprobs.text += tokenized[i]
    
    loop_time = time.perf_counter() - loop_start

    n_continuation_tokens = len(tokenized) - prefix_tokens
    stats = {
        "text_length": len(full_text),
        "text_token_count": len(tokenized),
        "prefix_token_count": prefix_tokens,
        "continuation_token_count": n_continuation_tokens,
        "tokenize_time": tokenize_time,
        "logprob_time": loop_time,
        "tokens_per_second": len(tokenized) / tokenize_time if tokenize_time > 0 else 0,
        "logprobs_per_second": n_continuation_tokens / loop_time if loop_time > 0 else 0
    }

    return logprobs, stats


def text_logprobs_fallback(
    text: str,
    generator: LLMGenerator,
    start_at: int = 0,
    stop_at: Optional[int] = None,
    settings: Optional[LLMSettings] = None
) -> Tuple[Optional[GenerationWithLogProbs], Optional[dict]]:
    """
    Compute logprobs for text starting at a given token index using token-by-token approach.
    
    This is a fallback method for generators without native compute_logprobs.
    
    Args:
        text: Full text to process
        generator: LLM generator to use
        start_at: Token index to start computing logprobs from
        stop_at: Optional token index to stop at
        settings: Optional LLM settings
        
    Returns:
        Tuple of (GenerationWithLogProbs, stats_dict) or (None, None) on failure
    """
    tokenize_start = time.perf_counter()
    tokenized = text_tokenize_fallback(text, generator, settings)
    tokenize_time = time.perf_counter() - tokenize_start

    if tokenized is None:
        return None, None

    step_settings = (settings or LLMSettings()).with_overrides(max_tokens=1)
    logprobs = GenerationWithLogProbs("", [])

    # Time the loop
    loop_start = time.perf_counter()
    actual_stop = min(len(tokenized), stop_at) if stop_at is not None else len(tokenized)
    for i in range(start_at, actual_stop):
        partial_text = "".join(tokenized[:i])

        _, step_logprobs = generator.generate_with_logprobs(partial_text, step_settings)
        
        if step_logprobs and step_logprobs[0].tokens:
            logprobs.tokens.append(step_logprobs[0].tokens[0])
            logprobs.text += tokenized[i]
    
    loop_time = time.perf_counter() - loop_start

    stats = {
        "text_length": len(text),
        "text_token_count": len(tokenized),
        "tokenize_time": tokenize_time,
        "logprob_token_count": actual_stop - start_at,
        "logprob_time": loop_time,
        "tokens_per_second": len(tokenized) / tokenize_time if tokenize_time > 0 else 0,
        "logprobs_per_second": (actual_stop - start_at) / loop_time if loop_time > 0 else 0
    }

    return logprobs, stats
