import logging
from .abstract_agent import AbstractAgent
from langchain.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)


class UserUnderstandingAgent(AbstractAgent):
    def __init__(self, model, **kwargs):
        self._llm = model

    @property
    def prompt(self):
        return SystemMessage(
            "You're a user understanding agent"
            "Your job is to gain a high-level understanding of the user"
            "from the user context"
            "You shall use your artificial brain to gain the answer."
            "You're a professional, you can do this."
            "Don't hallucinate.\n\n"
        )

    def act(self, state, **kwargs):
        result = self._llm.invoke(
            [
                self.prompt,
                HumanMessage(state.messages[-1].content),
            ]
        )

        logger.info(result)
        return {"user_understanding": result}
