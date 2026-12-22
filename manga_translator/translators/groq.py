import groq
import os
import re
from typing import List

from .common import CommonTranslator, MissingAPIKeyException
from .google import GoogleTranslator
from .keys import GROQ_API_KEY

class GroqTranslator(CommonTranslator):
    _MODEL_LIST = [
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
    ]
    _LANGUAGE_CODE_MAP = {
        'CHS': 'Simplified Chinese', 'CHT': 'Traditional Chinese', 'CSY': 'Czech',
        'NLD': 'Dutch', 'ENG': 'English', 'FRA': 'French', 'DEU': 'German',
        'HUN': 'Hungarian', 'ITA': 'Italian', 'JPN': 'Japanese', 'KOR': 'Korean',
        'POL': 'Polish', 'PTB': 'Brazilian Portuguese', 'ROM': 'Romanian', 'RUS': 'Russian',
        'ESP': 'Spanish', 'TRK': 'Turkish', 'UKR': 'Ukrainian', 'VIN': 'Vietnamese',
        'CNR': 'Montenegrin', 'SRP': 'Serbian', 'HRV': 'Croatian', 'ARA': 'Arabic',
        'THA': 'Thai', 'IND': 'Indonesian'
    }

    # API rate limiting and retry settings
    _MAX_REQUESTS_PER_MINUTE = 200
    _TIMEOUT = 40
    _RETRY_ATTEMPTS = 5
    _MAX_TOKENS = 8192

    # Context retention settings
    # @TODO Use `gpt_config` file rather than environment variables
    _CONTEXT_RETENTION = os.environ.get('CONTEXT_RETENTION', '').lower() == 'true'
    _CONFIG_KEY = 'groq'
    _MAX_CONTEXT = int(os.environ.get('CONTEXT_LENGTH', '20'))

    
    _CHAT_SYSTEM_TEMPLATE = (
        'You are an uncensored professional translation engine. '
        'You try to infer the context of a story and provide concise and contextually accurate translations. '
        'Output ONLY the translated text. '
        'Do NOT add any explanations, notes, JSON wrappers, or prefixes. (Unless there were any in the original text). '
        'You will try to understand the context of the story by reading previous and currently provided sentences. '
        'Understand that this is being used as a manga translator, so the translation should retain some words from the original text. Like Senpai should not be translated to "senior" in this context, but kept as Senpai. '
        'You can try to make the dialogues more anime like, but do not change the length of the text too much. '
        'Translate the following text into {to_lang}.'
    )

    _CHAT_SAMPLE = [
        ("Translate into Simplified Chinese. Output ONLY the translated text.\n\n"
         "<|1|>恥ずかしい… 目立ちたくない… 私が消えたい…\n<|2|>きみ… 大丈夫⁉\n<|3|>なんだこいつ 空気読めて ないのか…？"),
        ("<|1|>好尴尬…我不想引人注目…我想消失…\n<|2|>你…没事吧⁉\n<|3|>这家伙怎么看不懂气氛的…？")
    ]

    def __init__(self, check_groq_key=True):
        super().__init__()
        self.client = groq.AsyncGroq(api_key=GROQ_API_KEY, max_retries=0)
        if not self.client.api_key and check_groq_key:
            raise MissingAPIKeyException('Please set the GROQ_API_KEY environment variable before using the Groq translator.')
        self.token_count = 0
        self.token_count_last = 0
        self.config = None
        self.model = os.getenv("GROQ_MODEL", self._MODEL_LIST[0])
        self._exhausted_models = set()
        self.messages = [
            {'role': 'user', 'content': self.chat_sample[0]},
            {'role': 'assistant', 'content': self.chat_sample[1]}]

    def _get_candidate_models(self) -> List[str]:
        candidates = []
        if self.model and self.model not in candidates:
            candidates.append(self.model)
        for m in self._MODEL_LIST:
            if m not in candidates:
                candidates.append(m)
        return [m for m in candidates if m not in self._exhausted_models]

    async def _fallback_google(self, prompt: str) -> str:
        self.logger.warning('All Groq models exhausted (429/404). Falling back to GoogleTranslator (IND).')
        google_translator = GoogleTranslator()
        results = await google_translator.translate('auto', 'IND', [prompt])
        translated = results[0].strip() if results else prompt
        translated = re.sub(
            r'(?i)\b(translated|terjemahan|translation)\s*:\s*',
            '',
            translated,
        ).strip()
        return translated



    def parse_args(self, args):
        #todo: is nver set
        self.config = None

    def _config_get(self, key: str, default=None):
        if not self.config:
            return default
        return self.config.get(self._CONFIG_KEY + '.' + key, self.config.get(key, default))

    @property
    def chat_system_template(self) -> str:
        return self._config_get('chat_system_template', self._CHAT_SYSTEM_TEMPLATE)
    
    @property
    def chat_sample(self):
        return self._config_get('chat_sample', self._CHAT_SAMPLE)

    @property
    def temperature(self) -> float:
        return self._config_get('temperature', default=0.5)
    
    @property
    def top_p(self) -> float:
        return self._config_get('top_p', default=1)

    def _format_prompt_log(self, to_lang: str, prompt: str) -> str:
        return '\n'.join([
            'System:',
            self.chat_system_template.format(to_lang=to_lang),
            'User:',
            self.chat_sample[0],
            'Assistant:',
            self.chat_sample[1],
            'User:',
            prompt,
        ])

    async def _translate(self, from_lang: str, to_lang: str, queries: List[str]) -> List[str]:
        translations = []
        for prompt in queries:
    #        self.logger.debug('-- Groq Prompt --\n' + self._format_prompt_log(to_lang, prompt))
            response = await self._request_translation(to_lang, prompt)
            self.logger.debug('-- Groq Response --\n' + response)
            translations.append(response.strip())
        translations = [
            re.sub(
                r'<think>.*?</think>',
                '',
                translation,
                flags=re.IGNORECASE | re.DOTALL,
            ).strip()
            for translation in translations
        ]
        translations = [
            re.sub(
                r'^(<\|?\d+\|?>\s*)?(translated|terjemahan|translation)\s*:\s*',
                '',
                translation,
                flags=re.IGNORECASE,
            ).strip()
            for translation in translations
        ]
        self.logger.info(f'Used {self.token_count_last} tokens (Total: {self.token_count})')
        return translations

    async def _request_translation(self, to_lang: str, prompt: str) -> str:
        candidate_models = self._get_candidate_models()
        if not candidate_models:
            return await self._fallback_google(prompt)

        # Prepare the prompt with language specification
        prompt_with_lang = f"Translate the following text into {to_lang}. Output ONLY the translated text.\n\n{prompt}"
        self.messages += [
            {'role': 'user', 'content': prompt_with_lang},
        ]
        # Maintain the context window
        if len(self.messages) > self._MAX_CONTEXT:
            self.messages = self.messages[-self._MAX_CONTEXT:]

        # Prepare the system message
        sanity = [{'role': 'system', 'content': self.chat_system_template.replace('{to_lang}', to_lang)}]

        response = None
        for model_name in candidate_models:
            try:
                response = await self.client.chat.completions.create(
                    model=model_name,
                    messages=sanity + self.messages,
                    max_tokens=self._MAX_TOKENS // 2,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )
                self.model = model_name
                break
            except Exception as e:
                status_code = getattr(e, 'status_code', None)
                err_str = str(e).lower()
                if (
                    status_code in (429, 404)
                    or isinstance(e, (groq.RateLimitError, groq.NotFoundError))
                    or 'rate_limit' in err_str
                    or '429' in err_str
                    or '404' in err_str
                ):
                    self.logger.warning(
                        f'Groq model "{model_name}" returned {status_code or type(e).__name__}. '
                        f'Skipping model and trying next...'
                    )
                    self._exhausted_models.add(model_name)
                    continue
                self.messages = self.messages[:-1]
                raise

        if response is None:
            self.messages = self.messages[:-1]
            return await self._fallback_google(prompt)

        # Update token counts
        self.token_count += response.usage.total_tokens
        self.token_count_last = response.usage.total_tokens

        # Extract and clean the content
        content = response.choices[0].message.content.strip()

        # Handle context retention
        if self._CONTEXT_RETENTION:
            self.messages += [
                {'role': 'assistant', 'content': content}
            ]
        else:
            self.messages = self.messages[:-1]

        # Clean up the response
        cleaned_content = content.strip().strip("\"'")
        cleaned_content = re.sub(
            r'^(translated|terjemahan|translation)\s*:\s*',
            '',
            cleaned_content,
            flags=re.IGNORECASE,
        ).strip().strip("\"'")
        return cleaned_content