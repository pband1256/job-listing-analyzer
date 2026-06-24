'''
LLM provider abstraction layer
Currently support Gemini and Claude as interchangeable backends
'''

import os
from enum import Enum
from loguru import logger


class Provider(str, Enum):
    GEMINI = 'gemini'
    CLAUDE = 'claude'


DEFAULT_MODELS = {
    Provider.GEMINI: 'gemini-2.5-flash',
    Provider.CLAUDE: 'claude-sonnet-4-20250514',
}

PROVIDER_LABELS = {
    Provider.GEMINI: 'Google Gemini',
    Provider.CLAUDE: 'Anthropic Claude',
}

def get_llm(
    provider: Provider = Provider.GEMINI,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
):
    '''
    Create a LangChain chat model for the specified provider
    args:
        provider:       which LLM provider to use
        model:          model identifier, uses provider default if None
        temperature:    sampling temperature (0 = deterministic)
        max_tokens:     maximum tokens in the response
    returns:
        LangChain BaseChatModel instance
    raises:
        ValueError:     missing API key
        ImportError:    provider's LangChain package not installed
    '''
    if model is None:
        model = DEFAULT_MODELS[provider]

    if provider == Provider.GEMINI:
        return _create_gemini(model, temperature, max_tokens)
    elif provider == Provider.CLAUDE:
        return _create_claude(model, temperature, max_tokens)
    else:
        raise ValueError(f'Unsupported provider: {provider}')


def _create_gemini(model: str, temperature: float, max_tokens: int):
    # Create a Gemini LLM with LangChain
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError:
        raise ImportError(
            'Install langchain-google-genai: pip install langchain-google-genai'
        )

    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        raise ValueError(
            'GOOGLE_API_KEY in .env is required'
        )

    logger.info(f'Creating Gemini LLM: {model}')
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        google_api_key=api_key,
    )


def _create_claude(model: str, temperature: float, max_tokens: int):
    # Create a Claude LLM with LangChain
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError:
        raise ImportError(
            'Install langchain-anthropic: pip install langchain-anthropic'
        )

    api_key = os.getenv('ANTHROPIC_API_KEY')
    if not api_key:
        raise ValueError('ANTHROPIC_API_KEY in .env is required')

    logger.info(f'Creating Claude LLM: {model}')
    return ChatAnthropic(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        anthropic_api_key=api_key,
    )


def get_provider() -> list[Provider]:
    # Return providers with API keys configured, mostly for the UI
    available = []
    if os.getenv('GOOGLE_API_KEY'):
        available.append(Provider.GEMINI)
    if os.getenv('ANTHROPIC_API_KEY'):
        available.append(Provider.CLAUDE)
    return available


def validate_provider(provider: Provider) -> tuple[bool, str]:
    # Check if a provider is ready to use
    if provider == Provider.GEMINI:
        if not os.getenv('GOOGLE_API_KEY'):
            return False, 'GOOGLE_API_KEY not set'
        return True, 'Gemini ready'
    elif provider == Provider.CLAUDE:
        if not os.getenv('ANTHROPIC_API_KEY'):
            return False, 'ANTHROPIC_API_KEY not set'
        return True, 'Claude ready'
    return False, f'Unknown provider: {provider}'
