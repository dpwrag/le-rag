"""LLM initialisation and selection."""

import os
from langchain_ollama import ChatOllama
from langchain_core.language_models import BaseChatModel
from typing import Tuple, Callable
from langchain_google_genai import ChatGoogleGenerativeAI

LOCAL_MODEL = "hf.co/unsloth/Qwen3-1.7B-GGUF:Q4_K_M"
GOOGLE_MODEL = "gemma-4-31b-it"


_model_strategies: dict[str, Callable] = {}


def _register_model_strategy(name: str) -> Callable:
    """A decorator to register different model strategies."""

    def decorator(func: Callable):
        key = name
        _model_strategies[key] = func
        return func

    return decorator


def create_model() -> Tuple[BaseChatModel, str]:
    """Create model based on strategy defined in .env file.

    :return: The model based on the strategy, and the model's name.
    """
    strategy = os.environ.get("MODEL_STRATEGY", "local")
    return _model_strategies[strategy]()


@_register_model_strategy("local")
def _create_local_model() -> Tuple[ChatOllama, str]:
    return ChatOllama(
        model=LOCAL_MODEL,
        temperature=1.0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    ), LOCAL_MODEL


@_register_model_strategy("google")
def _create_google_model() -> Tuple[ChatGoogleGenerativeAI, str]:
    return ChatGoogleGenerativeAI(
        model=GOOGLE_MODEL,
        temperature=1.0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    ), GOOGLE_MODEL
