"""Test provider implementation for debugging."""
import logging
import random
from typing import Optional, List, Tuple

from ..base import LLMGenerator, GenerationWithLogProbs, TokenAlternative, TokenLogProbs
from ..settings import LLMSettings, ProviderSettings, ProviderType

logger = logging.getLogger(__name__)


def create_settings(
    timeout: int = 180,
    **kwargs
) -> ProviderSettings:
    """Create ProviderSettings for test provider."""
    return ProviderSettings(
        provider_type=ProviderType.TEST,
        timeout=timeout,
        **kwargs
    )


class LLMTest(LLMGenerator):
    """Test LLM generator for debugging purposes."""

    def __init__(self, provider_settings: ProviderSettings,
                 default_settings: Optional[LLMSettings] = None):
        super().__init__(provider_settings, default_settings)
        self.debug_mode = 'correct'
    
    def get_current_model(self) -> Optional[str]:
        """Get the current model name for test provider.
        
        Returns:
            A test model name string.
        """
        return "test-model"

    def generate_with_logprobs(self, prompt: str, settings: Optional[LLMSettings | dict] = None) -> Tuple[Optional[List[str]], Optional[List[GenerationWithLogProbs]]]:
        effective = self._get_effective_settings(settings)
        # Get debug_mode from provider_payload if provided, else use instance default
        debug_mode = effective.provider_payload.get('debug_mode', self.debug_mode)
        response = effective.provider_payload.get('response')

        if not response:
            self.error = "response not provided in settings.provider_payload"
            logger.error("response not provided in settings.provider_payload")
            return None, None

        if debug_mode == 'correct':
            result = response
        elif debug_mode == 'added_front':
            result = 'Sure, I can do that.\n\n' + response
        elif debug_mode == 'added_thinking':
            result = '<thinking>bla bla</thinking>\n' + response
        elif debug_mode == 'truncated':
            cut = random.randint(int(0.1*len(response)), int(0.9*len(response)))
            result = response[:cut]
        elif debug_mode == 'doubled':
            result = response + '\n\n' + response
        else:
            result = response  # default to correct

        result = self._clean_text(result, effective)

        if effective.logprobs:
            logprobs_data = self._generate_simulated_logprobs(result)
            return [result], [logprobs_data]
        return [result], None

    def _generate_simulated_logprobs(self, text: str) -> GenerationWithLogProbs:
        """Generate simulated logprobs for testing purposes."""
        # Simple tokenization by splitting on whitespace and punctuation
        import re
        tokens_raw = re.findall(r'\w+|[^\w\s]', text)

        tokens = []
        for i, token_str in enumerate(tokens_raw):
            # Simulate decreasing confidence
            logprob = -0.1 - (i * 0.05)
            generated = TokenAlternative(
                token_id=i,
                token_string=token_str,
                logprob=logprob
            )

            # Generate top alternatives
            top_alternatives = [generated]
            for j in range(4):
                alt_logprob = logprob - (j + 1) * 0.5
                top_alternatives.append(TokenAlternative(
                    token_id=i + 1000 + j,
                    token_string=f"alt_{j}",
                    logprob=alt_logprob
                ))

            token_logprobs = TokenLogProbs(
                generated=generated,
                top_alternatives=top_alternatives,
                generated_rank=0
            )
            tokens.append(token_logprobs)

        return GenerationWithLogProbs(text=text, tokens=tokens)
