import logging
from .abstract_agent import AbstractAgent
from langchain_core.prompts import PromptTemplate

logger = logging.getLogger(__name__)


class UserUnderstandingAgent(AbstractAgent):
    def __init__(self, model, **kwargs):
        self._llm = model

    @property
    def prompt(self):
        return PromptTemplate.from_template(
            "You're a user understanding agent"
            "Your job is to gain a high-level understanding of the user"
            "from the user context"
            "You shall use your artificial brain to gain the answer."
            "You're a professional, you can do this."
            "Don't hallucinate.\n\n"
            "User's context: {context}"
        )

    def act(self, state, **kwargs):
        chain = self.prompt | self._llm

        result: str = chain.invoke({"context": state.messages})
        logger.info(result)
        return {"user_understanding": result}
