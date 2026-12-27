import json
import logging

from langchain.chat_models import BaseChatModel
from langchain.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, create_model

logger = logging.getLogger(__name__)


class FoodDesire(BaseModel):
    constraints: list[str] = Field(
        description="Constraints identified in the human's message."
    )
    likes: list[str] = Field(
        description="Preferences identified in the human's message that they like."
    )
    dislikes: list[str] = Field(
        description="Preferences identified in the human's message that they dislike."
    )


class ChatIngestionAgent:
    """An agent that ingests data from

    :param AbstractAgent: AbstractAgent's base class.
    """

    def __init__(self, model: BaseChatModel, **kwargs):
        self.__model = model
        self.__cache: dict[str, dict[str, FoodDesire]] = {}

    @property
    def prompt(self) -> str:
        return (
            "Extract each user's food desires from a group chat about what to eat.\n"
            "Each message is formatted as '[name]: text'.\n\n"
            "For each user, sort what they say into:\n"
            "- constraints: hard rules an option must not break, such as diets, "
            "allergies, religious rules or budget limits.\n"
            "- likes: things they want or suggest, but could do without.\n"
            "- dislikes: things they'd rather avoid, but could accept.\n\n"
            "Rules:\n"
            "- Return exactly one entry per user, combining all of their messages.\n"
            "- Only attribute a desire to the person who expressed it, unless "
            "someone else clearly agrees with it.\n"
            "- Keep time limits, e.g. 'Italian food (today)'.\n"
            "- Treat a suggestion such as 'What about pizza?' as a like.\n"
            "- If a user changes their mind, keep the latest view.\n"
            "- Don't guess. Use an empty list if nothing was said.\n"
            "check whether that user already has one. If so, append to its lists "
            "instead of creating a new entry.\n"
            "- 'Today I don't want X' is a dislike, not a constraint.\n"
        )

    def act(self, session_id: str, *args: HumanMessage) -> dict[str, FoodDesire]:
        cached = self.__cache.get(session_id, {})
        if not args:
            return cached

        users = {k for k, _ in cached.items()} | {m.name for m in args}
        schema = create_model("GroupFoodDesire", **{u: FoodDesire for u in users})

        cached_desires = json.dumps(
            {u: d.model_dump() for u, d in cached.items()}, ensure_ascii=False
        )

        messages = [
            SystemMessage(
                f"{self.prompt}\n"
                f"Preferences so far: {cached_desires}\n"
                "Update them with the new messages. Keep anything "
                "the user hasn't changed or withdrawn."
            ),
            *(HumanMessage(f"[{m.name}]: {m.content}", name=m.name) for m in args),
        ]

        result = self.__model.with_structured_output(schema).invoke(messages)
        self.__cache[session_id] = {u: getattr(result, u) for u in users}
        return self.__cache[session_id]
