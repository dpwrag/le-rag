"""
Natural Language Inference (NLI) Agent:

This agent receives both the output from Initial cosine similarity-based
RAG and the initial user's context. The agent then check how the
metadata of the candidate items aligns with the user context and rate
it. Then, the agent filter only candidate items that has the alignment
score above the predefined threshold.
"""

import logging

from langchain.messages import HumanMessage, SystemMessage
from langsmith import traceable

from common.schemas import SelectedMenu, SelectedMenuList

from .abstract_agent import AbstractAgent

logger = logging.getLogger(__name__)


class NLIAgent(AbstractAgent):
    def __init__(self, model, **kwargs):
        self._llm = model.with_structured_output(SelectedMenuList)
        self.__threshold = 25
        self.__min_score = 0
        self.__max_score = 100

    @property
    def prompt(self):
        return SystemMessage(
            "You are a helpful assistant who is an expert in food and culinary "
            "recommendations.\n\n"
            "Your job is to evaluate menu items retrieved by your assistant friend. "
            f"Rate each item with a score from {self.__min_score} to {self.__max_score}. "
            f"Select only items that score {self.__threshold} or higher. "
            "For each selected item, provide its score and why you selected it."
        )

    @traceable(name="nli_ranker")
    def act(self, state, **kwargs):
        messages = [
            self.prompt,
            HumanMessage(
                f"User's context: {state.messages[-1].content}\n\n"
                f"Retrieved menu items: {state.menu_list}"
            ),
        ]

        result: SelectedMenuList = self._llm.invoke(messages)

        logger.info(result)

        return {"selected_menu_list": result.menu_list}
