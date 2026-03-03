"""KoboldCPP provider implementation."""
import logging
import requests
from typing import Optional, List, Any, Tuple

from ..base import LLMGenerator, GenerationWithLogProbs, TokenAlternative, TokenLogProbs
from ..settings import LLMSettings, ProviderSettings, ProviderType

logger = logging.getLogger(__name__)


def create_settings(
    base_url: str = 'http://localhost:5001',
    endpoint: str = '/api/v1/generate',
    timeout: int = 180,
    **kwargs
) -> ProviderSettings:
    """Create ProviderSettings for KoboldCPP provider.
    
    Args:
        base_url: Base URL including host and port (e.g., "http://localhost:5001")
        endpoint: API endpoint path (e.g., "/api/v1/generate")
        timeout: Request timeout in seconds
        **kwargs: Additional ProviderSettings arguments
    """
    return ProviderSettings(
        provider_type=ProviderType.KOBOLD,
        base_url=base_url,
        endpoint=endpoint,
        timeout=timeout,
        **kwargs
    )


class LLMKobold(LLMGenerator):
    """KoboldCPP API client"""
    
    def __init__(self, provider_settings: ProviderSettings,
                 default_settings: Optional[LLMSettings] = None):
        super().__init__(provider_settings, default_settings)
    
    def get_current_model(self) -> Optional[str]:
        """Get the current model name from KoboldCPP.
        
        Note: KoboldCPP does not have a dedicated endpoint for model information.
        This method returns None as per TODO.md instructions (DO NOT IMPLEMENT YET).
        
        Returns:
            None (not implemented for KoboldCPP yet)
        """
        # TODO: Implement when KoboldCPP adds model info endpoint
        return None

    def _build_payload(self, prompt: str, settings: LLMSettings) -> dict:
        """Build the API payload from effective settings."""
        payload = {
            "prompt": prompt,
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "max_length": settings.max_tokens,
            "n": settings.num_completions,
            "stop_sequence": settings.stop_sequences,
            "use_default_badwordsids": False,
        }

        if settings.logprobs:
            payload['logprobs'] = True

        # Add grammar if specified
        if settings.grammar:
            payload['grammar'] = settings.grammar

        # Add any unified sampling parameters
        if settings.repeat_penalty is not None:
            payload['rep_pen'] = settings.repeat_penalty
        if settings.repeat_last_n is not None:
            payload['rep_pen_range'] = settings.repeat_last_n

        # Merge provider-specific payload last (allows overriding unified params)
        payload.update(settings.provider_payload)

        return payload

    def generate_with_logprobs(self, prompt: str, settings: Optional[LLMSettings | dict] = None) -> Tuple[Optional[List[str]], Optional[List[GenerationWithLogProbs]]]:
        effective = self._get_effective_settings(settings)
        payload = self._build_payload(prompt, effective)

        logger.info("prompt: %s", prompt)

        json_response = self._make_request(self.provider_settings.get_url(), payload, timeout=effective.timeout)
        if json_response is None:
            return None, None

        results = json_response.get('results')
        if results is None:
            self.error = "API returned None results"
            logger.error("API returned None results")
            return None, None

        texts = []
        logprobs_list = []

        for r in results:
            text = r['text']
            cleaned_text = self._clean_text(text, effective)
            texts.append(cleaned_text)

            if effective.logprobs and 'logprobs' in r:
                logprobs_data = self._parse_kobold_logprobs(r['logprobs'], text)
                logprobs_list.append(logprobs_data)
            else:
                logprobs_list.append(None)

        return texts, logprobs_list if effective.logprobs else None

    def _parse_kobold_logprobs(self, logprobs_raw: Any, text: str) -> GenerationWithLogProbs:
        """Parse KoboldCPP logprobs into GenerationWithLogProbs structure."""
        tokens = []

        # KoboldCPP can return logprobs in different formats:
        # 1. List of token strings: ["token1", "token2", ...]
        # 2. List of dicts with token info: [{"token": "...", "logprob": ...}, ...]
        # 3. Dict with 'content' key containing token list (similar to OpenAI format)

        if isinstance(logprobs_raw, dict):
            # Format 3: Dict with content key
            logprobs_list = logprobs_raw.get('content', [])
        elif isinstance(logprobs_raw, list):
            logprobs_list = logprobs_raw
        else:
            # Unexpected format, return empty tokens
            logger.warning(f"Unexpected logprobs format: {type(logprobs_raw)}")
            return GenerationWithLogProbs(text=text, tokens=tokens)

        for token_data in logprobs_list:
            if isinstance(token_data, dict):
                # Format 2: Dict with token info
                generated = TokenAlternative(
                    token_id=token_data.get('token_id', 0),
                    token_string=token_data.get('token', ''),
                    logprob=token_data.get('logprob', 0.0)
                )

                # Parse top alternatives if available
                top_alternatives = []
                generated_rank = None
                if 'top_logprobs' in token_data:
                    for rank, alt in enumerate(token_data['top_logprobs']):
                        alt_token = TokenAlternative(
                            token_id=alt.get('token_id', 0),
                            token_string=alt.get('token', ''),
                            logprob=alt.get('logprob', 0.0)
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
            elif isinstance(token_data, str):
                # Format 1: Just a token string
                generated = TokenAlternative(
                    token_id=0,
                    token_string=token_data,
                    logprob=0.0
                )
                token_logprobs = TokenLogProbs(
                    generated=generated,
                    top_alternatives=[generated],
                    generated_rank=0
                )
                tokens.append(token_logprobs)

        return GenerationWithLogProbs(text=text, tokens=tokens)

    def get_last_logprobs(self) -> Optional[List[GenerationWithLogProbs]]:
        """
        Fetch the logprobs from the last generation via KoboldCPP's /api/extra/last_logprobs endpoint.

        Returns:
            List of GenerationWithLogProbs (one per completion), or None if the request failed
            or no logprobs are available. This matches the return format of generate_with_logprobs.
        """
        last_logprobs_url = self.provider_settings.get_url('/api/extra/last_logprobs')

        try:
            response = requests.get(last_logprobs_url, timeout=self.default_settings.timeout)
            response.raise_for_status()
            json_response = response.json()

            logprobs_raw = json_response.get('logprobs')
            if logprobs_raw is None:
                logger.warning("No logprobs available from last_logprobs endpoint")
                return None

            # Parse the logprobs using the existing parser
            # We pass an empty text since we don't have the original text from this endpoint
            # Return as a list to match generate_with_logprobs behavior
            return [self._parse_kobold_logprobs(logprobs_raw, "")]
        except requests.exceptions.RequestException as err:
            logger.error(f"Failed to fetch last logprobs: {err}")
            return None
