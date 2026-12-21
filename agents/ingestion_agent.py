import logging

from langchain.chat_models import BaseChatModel
from langchain.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


class HumanFoodDesire(BaseModel):
    constraints: list[str] = Field(
        description="Constraints identified in the human's message."
    )
    likes: list[str] = Field(
        description="Preferences identified in the human's message that they like."
    )
    dislikes: list[str] = Field(
        description="Preferences identified in the human's message that they dislike."
    )


class IngestionAgent:
    """An agent that ingests data from

    :param AbstractAgent: AbstractAgent's base class.
    """

    def __init__(self, model: BaseChatModel, **kwargs):
        self.__llm = model.with_structured_output(HumanFoodDesire)

    @property
    def prompt(self):
        return SystemMessage(
            "Thy job is to extract user's constraints (hard rules)\n"
            "And preferences (What the user like/dislike, but may be OK if they didn't get)\n"
        )

    def act(self, message: str) -> HumanFoodDesire:
        messages = [
            self.prompt,
            HumanMessage(message),
        ]
        return self.__llm.invoke(messages)
