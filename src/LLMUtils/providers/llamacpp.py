"""Llama.cpp provider implementation."""
import logging
import re
import requests
from typing import Optional, List, Dict, Any, Tuple

from ..base import LLMGenerator, GenerationWithLogProbs, TokenAlternative, TokenLogProbs
from ..settings import LLMSettings, ProviderSettings, ProviderType

from ..GBNFGrammar import Grammar, GrammarRule
logger = logging.getLogger(__name__)


def create_settings(
    base_url: str = 'http://localhost:8080',
    endpoint: str = '/completion',
    timeout: int = 180,
    **kwargs
) -> ProviderSettings:
    """Create ProviderSettings for llama.cpp provider.
    
    Args:
        base_url: Base URL including host and port (e.g., "http://localhost:8080")
        endpoint: API endpoint path (e.g., "/completion")
        timeout: Request timeout in seconds
        **kwargs: Additional ProviderSettings arguments
    """
    return ProviderSettings(
        provider_type=ProviderType.LLAMACPP,
        base_url=base_url,
        endpoint=endpoint,
        timeout=timeout,
        **kwargs
    )


class LLMLlamaCpp(LLMGenerator):
    """Llama.cpp server API client (llama-server)."""

    PROPS_ENDPOINT = '/props'
    
    def __init__(self, provider_settings: ProviderSettings,
                 default_settings: Optional[LLMSettings] = None):
        super().__init__(provider_settings, default_settings)
    
    MODELS_ENDPOINT = '/models'
    
    def get_current_model(self) -> Optional[str]:
        """Get the current model name from llama.cpp server's /props endpoint.
        
        Returns:
            The model path string, or None if unavailable.
        """
        props_url = self.provider_settings.get_url(self.PROPS_ENDPOINT)
        try:
            response = requests.get(props_url, timeout=self.default_settings.timeout)
            response.raise_for_status()
            json_response = response.json()
            model_path = json_response.get('model_path')
            if model_path:
                # Extract just the model name from the full path
                return model_path.split('/')[-1] if '/' in model_path else model_path
            return None
        except requests.exceptions.RequestException as err:
            logger.error(f"Failed to get model from /props: {err}")
            return None
    
    def get_available_models(self) -> List[str]:
        """Get list of available models from llama.cpp server's /models endpoint.
        
        Returns:
            List of model ID strings, or empty list if unavailable.
        """
        models_url = self.provider_settings.get_url(self.MODELS_ENDPOINT)
        try:
            response = requests.get(models_url, timeout=self.default_settings.timeout)
            response.raise_for_status()
            json_response = response.json()
            # Response format: {"data": [{"id": "model-name", ...}, ...]}
            data = json_response.get('data', [])
            models = [model.get('id', '') for model in data if model.get('id')]
            # Filter out non-first shards (e.g., model-00002-of-00002.gguf)
            return self._filter_first_shards(models)
        except requests.exceptions.RequestException as err:
            logger.error(f"Failed to get available models from /models: {err}")
            return []

    def _filter_first_shards(self, models: List[str]) -> List[str]:
        """Filter model list to only include first shards.
        
        Model shards follow the pattern: name-00001-of-NNNNN.gguf
        Only the first shard (00001-of-*) is a valid model to load.
        
        Args:
            models: List of model filenames
            
        Returns:
            List with only first shards included
        """
        # Pattern to match shard numbering: -XXXXX-of-YYYYY
        # This regex matches the pattern and captures the shard number
        shard_pattern = re.compile(r'-(\d{5})-of-\d+$', re.IGNORECASE)
        
        filtered = []
        for model in models:
            match = shard_pattern.search(model)
            if match:
                # Check if this is the first shard (00001)
                shard_num = match.group(1)
                if shard_num == '00001':
                    filtered.append(model)
                # Otherwise skip this non-first shard
            else:
                # No shard pattern found, include the model as-is
                filtered.append(model)
        
        return filtered


    def compute_logprobs(self, prompt: str, text: str, logprobs_top_k_alternatives = 5) -> GenerationWithLogProbs:
        """computes the logprobs for text
        
        arguments:
        - prompt: prefixed to text, logprobs are not generated
        - text: text to compute logprobs for
        - logprobs_top_k_alternatives: the top k logprobs to return per token

        returns:
        - GenerationWithLogProbs instance or None. If None, check generator error code.
        """
        grammar = Grammar(GrammarRule.literal("root", text))
        grammar_str = grammar.to_string()
        generated_text, logprobs = self.generate_with_logprobs(prompt, LLMSettings(num_completions=1, grammar=grammar_str, logprobs=True, logprobs_top_k_alternatives=logprobs_top_k_alternatives))
        if logprobs is None:
            return None
        return logprobs[0]

    def tokenize(self, text: str) -> Optional[List[str]]:
        """
        Tokenize text using the llama.cpp /tokenize endpoint.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of token piece strings, or None if an error occurred
        """
        payload = {
            "content": text,
            "with_pieces": True
        }
        
        json_response = self._make_request(
            self.provider_settings.get_url("/tokenize"),
            payload,
            timeout=self.default_settings.timeout
        )
        
        if json_response is None:
            return None
        
        # Response format: {"tokens": [{"id": 123, "piece": "Hello"}, ...]}
        tokens = json_response.get('tokens', [])
        return [token.get('piece', '') for token in tokens]

    def _build_payload(self, prompt: str, settings: LLMSettings, chat=False) -> dict:
        """Build the API payload from effective settings."""

        if chat:
            messages = []


            # Use unified system_prompt
            if settings.system_prompt:
                messages.append({"role": "system", "content": settings.system_prompt})

            messages.append({"role": "user", "content": prompt})

            payload = {"messages": messages}
        else:
            payload = {"prompt": prompt}

        # Add model parameter if specified in provider settings
        if self.provider_settings.model:
            payload["model"] = self.provider_settings.model

        payload.update({
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "top_p": settings.top_p,
            "n": settings.num_completions,
        })

        # Handle stop sequences - llama.cpp uses array format
        if settings.stop_sequences:
            payload["stop"] = settings.stop_sequences

        if settings.logprobs:
            # Native llama.cpp /completion endpoint uses 'n_probs' parameter
            # to specify number of top logprobs to return
            payload["n_probs"] = settings.logprobs_top_k_alternatives

        if settings.grammar:
            payload["grammar"] = settings.grammar

        if settings.min_p is not None:
            payload["min_p"] = settings.min_p
        if settings.repeat_penalty is not None:
            payload["repeat_penalty"] = settings.repeat_penalty
        if settings.repeat_last_n is not None:
            payload["repeat_last_n"] = settings.repeat_last_n
        if settings.penalize_nl is not None:
            payload["penalize_nl"] = settings.penalize_nl
        if settings.mirostat is not None:
            payload["mirostat"] = settings.mirostat
        if settings.mirostat_eta is not None:
            payload["mirostat_eta"] = settings.mirostat_eta
        if settings.mirostat_tau is not None:
            payload["mirostat_tau"] = settings.mirostat_tau

        # Merge provider-specific payload last
        payload.update(settings.provider_payload)

        return payload

    def generate_with_logprobs(self, prompt: str, settings: Optional[LLMSettings | dict] = None) -> Tuple[Optional[List[str]], Optional[List[GenerationWithLogProbs]]]:
        effective = self._get_effective_settings(settings)
        payload = self._build_payload(prompt, effective)

        logger.info("prompt: %s", prompt)

        chat = False

        if chat:
            request_url = self.provider_settings.get_url('/v1/chat/completions')
        else:
            request_url = self.provider_settings.get_url()
            

        json_response = self._make_request(request_url, payload, timeout=effective.timeout)
        if json_response is None:
            return None, None

        # Extract model name from response if available
        if 'model' in json_response:
            self._last_used_model = json_response['model']

        texts = []
        logprobs_list = []

        if chat:
            # OpenAI-compatible chat format
            for choice in json_response.get('choices', []):
                text = choice['message']['content']
                cleaned_text = self._clean_text(text, effective)
                texts.append(cleaned_text)

                if effective.logprobs and 'logprobs' in choice:
                    logprobs_data = self._parse_llama_logprobs(choice['logprobs'], text)
                    logprobs_list.append(logprobs_data)
                else:
                    logprobs_list.append(None)
        else:
            # Native llama.cpp /completion endpoint returns flat structure
            text = json_response.get('content', '')
            cleaned_text = self._clean_text(text, effective)
            texts.append(cleaned_text)

            if effective.logprobs and 'completion_probabilities' in json_response:
                logprobs_data = self._parse_native_logprobs(json_response['completion_probabilities'], text)
                logprobs_list.append(logprobs_data)
            else:
                logprobs_list.append(None)

        return texts, logprobs_list if effective.logprobs else None

    def _parse_llama_logprobs(self, logprobs_raw: Dict[str, Any], text: str) -> GenerationWithLogProbs:
        """Parse llama.cpp logprobs into GenerationWithLogProbs structure."""
        tokens = []
        content = logprobs_raw.get('content', [])

        for token_data in content:
            generated = TokenAlternative(
                token_id=token_data.get('token_id', 0),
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
                    token_id=alt.get('token_id', 0),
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

    def _parse_native_logprobs(self, tokens_raw: List[Dict[str, Any]], text: str) -> GenerationWithLogProbs:
        """Parse native llama.cpp /completion endpoint logprobs format.
        
        The native endpoint returns tokens in completion_probabilities:
        [{'id': 330, 'token': ' "', 'bytes': [...], 'logprob': -1.29, 'top_logprobs': [...]}, ...]
        
        Each top_logprobs entry contains alternative tokens:
        [{'id': 330, 'token': ' "', 'bytes': [...], 'logprob': -1.29}, ...]
        """
        tokens = []
        
        for token_data in tokens_raw:
            generated = TokenAlternative(
                token_id=token_data.get('id', 0),
                token_string=token_data.get('token', ''),
                logprob=token_data.get('logprob', 0.0),
                bytes=token_data.get('bytes')
            )

            # Parse top alternatives from top_logprobs
            top_alternatives = []
            generated_rank = None
            top_logprobs = token_data.get('top_logprobs', [])
            for rank, alt in enumerate(top_logprobs):
                alt_token = TokenAlternative(
                    token_id=alt.get('id', 0),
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

    def complete(self, prompt: str, settings: Optional[LLMSettings] = None) -> Tuple[Optional[List[str]], Optional[List[GenerationWithLogProbs]]]:
        """
        Use llama.cpp's non-chat completion endpoint.
        
        This is useful for raw completion without chat templating.
        """
        effective = self._get_effective_settings(settings)
        return_logprobs = effective.logprobs

        payload = {
            "prompt": prompt,
            "temperature": effective.temperature,
            "max_tokens": effective.max_tokens,
            "top_p": effective.top_p,
            "n": effective.num_completions,
        }

        if effective.stop_sequences:
            payload["stop"] = effective.stop_sequences

        if return_logprobs:
            # Native llama.cpp /completion endpoint uses 'n_probs' parameter
            payload["n_probs"] = effective.logprobs_top_k_alternatives

        # Handle grammar for completion endpoint using unified grammar field
        if effective.grammar:
            grammar = effective.grammar
            if isinstance(grammar, str) and (grammar.startswith('root <- ') or grammar.startswith('\n')):
                payload["grammar"] = grammar
            elif isinstance(grammar, str):
                payload["grammar_file"] = grammar

        # Merge provider-specific payload
        payload.update(effective.provider_payload)

        request_url = self.provider_settings.get_url('/completion')
        json_response = self._make_request(request_url, payload, timeout=effective.timeout)
        if json_response is None:
            return None, None

        # Extract model name from response if available
        if 'model' in json_response:
            self._last_used_model = json_response['model']

        texts = []
        logprobs_list = []

        # Native llama.cpp /completion endpoint returns flat structure
        # Response format: {'content': '...', 'completion_probabilities': [], 'stop': True, ...}
        text = json_response.get('content', '')
        cleaned_text = self._clean_text(text, effective)
        texts.append(cleaned_text)

        if return_logprobs and 'completion_probabilities' in json_response:
            logprobs_data = self._parse_native_logprobs(json_response['completion_probabilities'], text)
            logprobs_list.append(logprobs_data)
        else:
            logprobs_list.append(None)

        return texts, logprobs_list if return_logprobs else None

    def _parse_completion_logprobs(self, logprobs_raw: Any, text: str) -> GenerationWithLogProbs:
        """Parse completion endpoint logprobs (different format than chat)."""
        tokens = []

        # Completion endpoint logprobs format differs from chat
        if isinstance(logprobs_raw, list):
            for token_data in logprobs_raw:
                generated = TokenAlternative(
                    token_id=token_data.get('id', 0),
                    token_string=token_data.get('text', ''),
                    logprob=token_data.get('logprob', 0.0)
                )
                token_logprobs = TokenLogProbs(
                    generated=generated,
                    top_alternatives=[generated],
                    generated_rank=0
                )
                tokens.append(token_logprobs)
        elif isinstance(logprobs_raw, dict):
            # May have 'tokens' key
            token_list = logprobs_raw.get('tokens', [])
            for token_data in token_list:
                generated = TokenAlternative(
                    token_id=token_data.get('id', 0),
                    token_string=token_data.get('text', ''),
                    logprob=token_data.get('logprob', 0.0)
                )
                token_logprobs = TokenLogProbs(
                    generated=generated,
                    top_alternatives=[generated],
                    generated_rank=0
                )
                tokens.append(token_logprobs)

        return GenerationWithLogProbs(text=text, tokens=tokens)
