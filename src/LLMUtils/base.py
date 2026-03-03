"""LLM Base - Abstract base class and data types for LLM generators."""
import logging
import requests
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from abc import ABC, abstractmethod

from .settings import LLMSettings, ProviderSettings

logger = logging.getLogger(__name__)


@dataclass
class TokenAlternative:
    """A single token alternative with its log probability."""
    token_id: int
    token_string: str
    logprob: float
    bytes: Optional[List[int]] = None  # Optional: UTF-8 byte representation


@dataclass
class TokenLogProbs:
    """Log probability data for a single generated token position."""
    # The actual generated token
    generated: TokenAlternative
    # Top-k alternative tokens at this position (may include generated token)
    top_alternatives: List[TokenAlternative]
    # Position in top_alternatives list if generated token is included, else None
    generated_rank: Optional[int] = None


@dataclass
class GenerationWithLogProbs:
    """Complete generation result with per-token log probabilities."""
    text: str
    tokens: List[TokenLogProbs]  # One entry per generated token


class LLMGenerator(ABC):
    """Abstract base class for LLM generators."""

    def __init__(self, provider_settings: ProviderSettings,
                 default_settings: Optional[LLMSettings] = None):
        self.default_settings = LLMSettings.default() | default_settings
        self.provider_settings = provider_settings
        self.error = None
        self._last_used_model: Optional[str] = None

    @property
    def last_used_model(self) -> Optional[str]:
        """Get the model name from the last generation, if available.
        
        Returns:
            The model name string, or None if not available or no generation has occurred.
        """
        return self._last_used_model

    @abstractmethod
    def get_current_model(self) -> Optional[str]:
        """Get the current model name from the provider.
        
        This method should query the provider's API to get the currently loaded
        model name, if supported by the provider.
        
        Returns:
            The model name string, or None if not supported or unavailable.
        """
        pass

    def generate(self, prompt: str, settings: Optional[LLMSettings | dict] = None) -> Optional[List[str]]:
        """
        Generate completions for the given prompt without logprobs.

        This is a convenience wrapper that calls generate_with_logprobs
        with logprobs=False in settings and returns only the generated texts.

        Args:
            prompt: The input prompt
            settings: Optional per-call settings that override defaults

        Returns:
            List of generated text strings, or None if an error occurred
        """
        # Create settings with logprobs=False
        if settings is None:
            override = {'logprobs': False}
        else:
            override = settings | {'logprobs': False}
        texts, _ = self.generate_with_logprobs(prompt, override)
        return texts

    @abstractmethod
    def generate_with_logprobs(self, prompt: str, settings: Optional[LLMSettings | dict] = None) -> Tuple[Optional[List[str]], Optional[List[GenerationWithLogProbs]]]:
        """
        Generate completions with full log probability information.

        The logprobs setting is determined by the effective settings (from
        settings.logprobs or default_settings.logprobs).

        Args:
            prompt: The input prompt
            settings: Optional per-call settings that override defaults (can be LLMSettings or dict)

        Returns:
            Tuple of (texts, logprobs) where:
            - texts: List of generated text strings, or None if error
            - logprobs: List of GenerationWithLogProbs (one per completion), or None if logprobs=False or error
        """
        pass

    def _get_effective_settings(self, override: Optional[LLMSettings | dict]) -> LLMSettings:
        """Get the effective settings by merging defaults with overrides."""
        if override is None:
            return self.default_settings
        return self.default_settings | override

    def _remove_end_of_text(self, text: str, settings: LLMSettings) -> str:
        """Remove stop sequences from generated text."""
        for stop_seq in settings.stop_sequences:
            text = text.split(stop_seq)[0]
        return text


    def _clean_text(self, text: str, settings: LLMSettings) -> str:
        text = self._remove_end_of_text(text, settings)
        # TODO: remove thinking, when present?
        return text

    def _make_request(self, url: str, payload: dict, 
                      headers: Optional[dict] = None,
                      timeout: Optional[int] = None) -> Optional[dict]:
        """
        Make an HTTP POST request to the LLM API with unified error handling.
        
        Args:
            url: The API endpoint URL
            payload: The JSON payload to send
            headers: Optional HTTP headers
            timeout: Optional timeout override (defaults to settings.timeout)
            
        Returns:
            JSON response as dict, or None if an error occurred
        """
        self.error = None
        timeout = timeout or self.default_settings.timeout
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as err:
            self.error = err
            logger.error(err)
        except requests.exceptions.ConnectionError as err:
            self.error = err
            logger.error(err)
        except requests.exceptions.Timeout as err:
            self.error = err
            logger.error(err)
        except requests.exceptions.RequestException as err:
            self.error = err
            logger.error(err)
        return None
