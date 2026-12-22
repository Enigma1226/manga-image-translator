import urllib.request
from typing import List, Optional, Sequence

from googletrans import Translator as GoogleTransClient

from .common import CommonTranslator
from .keys import OPENAI_HTTP_PROXY


class GoogleTranslator(CommonTranslator):
    _LANGUAGE_CODE_MAP = {
        'CHS': 'zh-CN',
        'CHT': 'zh-TW',
        'JPN': 'ja',
        'ENG': 'en',
        'KOR': 'ko',
        'VIN': 'vi',
        'CSY': 'cs',
        'NLD': 'nl',
        'FRA': 'fr',
        'DEU': 'de',
        'HUN': 'hu',
        'ITA': 'it',
        'POL': 'pl',
        'PTB': 'pt',
        'ROM': 'ro',
        'RUS': 'ru',
        'ESP': 'es',
        'TRK': 'tr',
        'UKR': 'uk',
        'ARA': 'ar',
        'SRP': 'sr',
        'HRV': 'hr',
        'THA': 'th',
        'IND': 'id',
        'FIL': 'tl',
    }

    def __init__(
        self,
        service_urls: Optional[Sequence[str]] = None,
        timeout: float = 10.0,
    ):
        super().__init__()
        proxies = urllib.request.getproxies()
        proxy = proxies.get('https') or proxies.get('http')
        if not proxy and OPENAI_HTTP_PROXY:
            proxy = OPENAI_HTTP_PROXY
            if '://' not in proxy:
                proxy = f'http://{proxy}'

        client_args = {
            'timeout': timeout,
            'raise_exception': True,
        }
        if service_urls is not None:
            client_args['service_urls'] = service_urls
        if proxy:
            client_args['proxy'] = proxy

        self.client = GoogleTransClient(**client_args)

    async def _translate(
        self,
        from_lang: str,
        to_lang: str,
        queries: List[str],
    ) -> List[str]:
        responses = await self.client.translate(
            queries,
            dest=to_lang,
            src=from_lang,
        )
        if not isinstance(responses, list):
            responses = [responses]
        return [response.text for response in responses]

    async def unload(self, device: str = None):
        await self.client.aclose()
