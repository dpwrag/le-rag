from typing import Optional

from abc import ABC, abstractmethod
from langchain_core.language_models import BaseChatModel
from common.schemas import AgentState
from langchain.messages import SystemMessage


class AbstractAgent(ABC):
    def __init__(self, model: BaseChatModel, **kwargs):
        self._llm = None
        raise NotImplementedError()

    @property
    @abstractmethod
    def prompt(self) -> SystemMessage:
        """
        The prompt of the agent

        :return: the agent's prompt.
        """
        raise NotImplementedError()

    @abstractmethod
    def act(self, state: Optional[AgentState] = None, **kwargs) -> any:
        """The action of the agent"""
        raise NotImplementedError()
