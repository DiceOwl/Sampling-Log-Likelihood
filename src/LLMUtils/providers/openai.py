"""OpenAI-compatible provider implementation."""
import logging
from typing import Optional, List, Dict, Any, Tuple

from ..base import LLMGenerator, GenerationWithLogProbs, TokenAlternative, TokenLogProbs
from ..settings import LLMSettings, ProviderSettings, ProviderType

logger = logging.getLogger(__name__)


def create_settings(
    api_key: str = None,
    model: str = "gpt-3.5-turbo",
    base_url: str = 'https://api.openai.com',
    endpoint: str = '/v1/chat/completions',
    timeout: int = 180,
    **kwargs
) -> ProviderSettings:
    """Create ProviderSettings for OpenAI-compatible provider.
    
    Args:
        api_key: OpenAI API key
        model: Model identifier (e.g., "gpt-3.5-turbo", "gpt-4")
        base_url: Base URL including host (e.g., "https://api.openai.com")
        endpoint: API endpoint path (e.g., "/v1/chat/completions")
        timeout: Request timeout in seconds
        **kwargs: Additional ProviderSettings arguments
    """
    return ProviderSettings(
        provider_type=ProviderType.OPENAI,
        base_url=base_url,
        endpoint=endpoint,
        api_key=api_key,
        model=model,
        timeout=timeout,
        **kwargs
    )


class LLMOpenAI(LLMGenerator):
    """OpenAI-compatible API client."""
    
    def __init__(self, provider_settings: ProviderSettings,
                 default_settings: Optional[LLMSettings] = None):
        super().__init__(provider_settings, default_settings)
    
    def get_current_model(self) -> Optional[str]:
        """Get the current model name for OpenAI.
        
        Note: OpenAI does not have a dedicated endpoint for model information.
        Returns the configured model name instead.
        
        Returns:
            The configured model name string.
        """
        # TODO: Implement when OpenAI support is needed
        # For now, return the configured model
        return self.provider_settings.model

    def _build_payload(self, prompt: str, settings: LLMSettings) -> dict:
        """Build the API payload from effective settings."""
        messages = []

        # Use unified system_prompt
        if settings.system_prompt:
            messages.append({"role": "system", "content": settings.system_prompt})

        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.provider_settings.model,
            "messages": messages,
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "top_p": settings.top_p,
            "n": settings.num_completions,
            "stop": settings.stop_sequences or None,
        }

        if settings.logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = settings.logprobs_top_k_alternatives

        # Merge provider-specific payload last
        payload.update(settings.provider_payload)

        return payload

    def generate_with_logprobs(self, prompt: str, settings: Optional[LLMSettings | dict] = None) -> Tuple[Optional[List[str]], Optional[List[GenerationWithLogProbs]]]:
        if not self.provider_settings.api_key:
            self.error = "API key not set"
            logger.error("API key not set")
            return None, None

        effective = self._get_effective_settings(settings)
        payload = self._build_payload(prompt, effective)
        headers = {"Authorization": f"Bearer {self.provider_settings.api_key}"}

        logger.info("prompt: %s", prompt)

        json_response = self._make_request(self.provider_settings.get_url(), payload, headers, effective.timeout)
        if json_response is None:
            return None, None

        # Extract model name from response if available
        if 'model' in json_response:
            self._last_used_model = json_response['model']

        texts = []
        logprobs_list = []

        for choice in json_response.get('choices', []):
            res = choice['message']['content']
            res = self._clean_text(res, effective)
            texts.append(res)

            if effective.logprobs and 'logprobs' in choice:
                logprobs_data = self._parse_openai_logprobs(choice['logprobs'], res)
                logprobs_list.append(logprobs_data)
            else:
                logprobs_list.append(None)

        return texts, logprobs_list if effective.logprobs else None

    def _parse_openai_logprobs(self, logprobs_raw: Dict[str, Any], text: str) -> GenerationWithLogProbs:
        """Parse OpenAI logprobs into GenerationWithLogProbs structure."""
        tokens = []
        content = logprobs_raw.get('content', [])

        for i, token_data in enumerate(content):
            generated = TokenAlternative(
                token_id=0,  # OpenAI doesn't provide token IDs directly
                token_string=token_data.get('token', ''),
                logprob=token_data.get('logprob', 0.0),
                bytes=token_data.get('bytes')
            )

            # Parse top alternatives
            top_alternatives = []
            generated_rank = None
            top_logprobs = token_data.get('top_logprobs', [])
            for rank, alt in enumerate(top_logprobs):
                alt_token = TokenAlternative(
                    token_id=0,
                    token_string=alt.get('token', ''),
                    logprob=alt.get('logprob', 0.0),
                    bytes=alt.get('bytes')
                )
                top_alternatives.append(alt_token)
                if alt.get('token') == generated.token_string:
                    generated_rank = rank

            token_logprobs = TokenLogProbs(
                generated=generated,
                top_alternatives=top_alternatives,
                generated_rank=generated_rank
            )
            tokens.append(token_logprobs)

        return GenerationWithLogProbs(text=text, tokens=tokens)
