"""LLM Settings - Provider and Generation settings."""
import logging
from dataclasses import dataclass, field, replace, fields
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


# Provider type constants
class ProviderType:
    KOBOLD = "kobold"
    OPENAI = "openai"
    LLAMACPP = "llamacpp"
    TEST = "test"


@dataclass(frozen=True)
class ProviderSettings:
    """Settings for connecting to an LLM provider.
    
    This separates connection/auth configuration from generation parameters.
    
    Attributes:
        provider_type: The type of provider (e.g., "kobold", "openai", "llamacpp", "test")
        base_url: The base URL including host and port (e.g., "http://localhost:8080")
        endpoint: The API endpoint path (e.g., "/completion" or "/v1/chat/completions")
        api_key: Optional API key for authentication
        model: Model identifier (used by some providers like OpenAI)
        timeout: Default timeout for API requests in seconds
    """
    provider_type: str = ProviderType.KOBOLD  # e.g., "kobold", "openai", "llamacpp", "test"
    base_url: str = "http://localhost:5001"  # e.g., "http://localhost:8080"
    endpoint: str = "/api/v1/generate"  # e.g., "/completion" or "/v1/chat/completions"
    api_key: Optional[str] = None
    model: str = ""
    
    # Default timeout for API requests
    timeout: int = 180
    
    def get_url(self, endpoint: Optional[str] = None) -> str:
        """Get the full URL for API requests.
        
        Constructs URL from base_url + endpoint.
        
        Args:
            endpoint: Optional endpoint path to use instead of self.endpoint.
                      If None, uses self.endpoint.
        
        Returns:
            The full URL string for the API endpoint.
        """
        effective_endpoint = endpoint if endpoint is not None else self.endpoint
        return self.base_url.rstrip('/') + '/' + effective_endpoint.lstrip('/')


@dataclass(frozen=True)
class LLMSettings:
    """Unified settings for LLM generation.
    
    Core parameters are standardized across providers.
    Provider-specific parameters go in provider_payload dict.
    The translation into of all settings into an appropriate payload
    is done in the provider-specific generator class.

    LLMSettings.default generates minimal functional defaults.
    """
    temperature: float = None
    max_tokens: int = None
    top_p: float = None
    stop_sequences: List[str] = field(default_factory=list)
    num_completions: int = None  # Number of completions to generate
    timeout: int = None
    
    # Logprobs configuration
    logprobs: bool = False  # Whether to request logprobs from the API
    logprobs_top_k_alternatives: int = 5  # Number of top alternatives to include in logprobs
    
    # Generation constraints (supported by multiple providers)
    grammar: Optional[str] = None  # GBNF grammar as string
    system_prompt: Optional[str] = None  # For chat models
    
    # typical sampling parameters
    min_p: Optional[float] = None
    repeat_penalty: Optional[float] = None
    repeat_last_n: Optional[int] = None
    penalize_nl: Optional[bool] = None
    mirostat: Optional[int] = None
    mirostat_eta: Optional[float] = None
    mirostat_tau: Optional[float] = None
    
    # Provider-specific parameters (merged verbatim into API payload)
    provider_payload: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def default(cls):
        settings = LLMSettings(
            temperature = 0.5,
            max_tokens = 500,
            top_p = 0.9,
            num_completions = 1,
            timeout = 180,
        )
        return settings

    def with_overrides(self, **kwargs) -> "LLMSettings":
        """Create a new settings instance with overridden values.
        
        None values are filtered out to preserve defaults.
        provider_payload dicts are merged, not replaced.
        """
        # Filter out None values to preserve defaults
        filtered_kwargs = {k: v for k, v in kwargs.items() if v is not None}
        
        # Handle nested 'provider_payload' dict merging
        if 'provider_payload' in filtered_kwargs:
            merged_payload = {**self.provider_payload, **filtered_kwargs['provider_payload']}
            filtered_kwargs['provider_payload'] = merged_payload
        
        return replace(self, **filtered_kwargs)
    
    def __or__(self, other: "LLMSettings | dict | None") -> "LLMSettings":
        """Merge two settings, with 'other' taking precedence.
        
        This enables: effective = default_settings | override_settings
        or: effective = default_settings | {'temperature': 0.9, 'max_tokens': 100}
        
        None values in 'other' are ignored, preserving defaults from 'self'.
        For dict 'other', unsupported keys are logged and discarded.
        """
        # Get valid field names
        valid_fields = {f.name for f in fields(self)}
        
        # Build kwargs from 'other', skipping None values
        kwargs = {}
        unsupported_keys = []

        if other is None:
            return self
        elif isinstance(other, dict):
            for key, value in other.items():
                if key in valid_fields:
                    if value is not None:
                        kwargs[key] = value
                else:
                    unsupported_keys.append(key)
            
            if unsupported_keys:
                logger.warning(
                    "LLMSettings.__or__: Ignoring unsupported keys in dict override: %s. "
                    "Valid fields are: %s",
                    unsupported_keys, sorted(valid_fields)
                )
        elif isinstance(other, LLMSettings):
            for f in fields(other):
                value = getattr(other, f.name)
                if value is not None:
                    kwargs[f.name] = value
        else:
            return NotImplemented
        
        return self.with_overrides(**kwargs)
