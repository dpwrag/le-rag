from agents import ChatIngestionAgent
from langchain.messages import HumanMessage
from infrastructure import create_model

SESSION_ID = "unique-session-id"
model, _ = create_model()
chat_ingestion_agent = ChatIngestionAgent(model=model)

example_chat_block = [
    HumanMessage(name="Alpha", content="I'm a vegetarian"),
    HumanMessage(name="Beta", content="Yeah but I wanna eat beef wellington"),
    HumanMessage(
        name="Gamma",
        content="Anyways I don't wanna eat Thai food today. I ate it all day and it sucks",
    ),
    HumanMessage(name="Alpha", content="What about German food?"),
]


result = chat_ingestion_agent.act(SESSION_ID, *example_chat_block)
print(result)

example_chat_block_2 = [
    HumanMessage(name="Beta", content="LGTM"),
    HumanMessage(name="Alpha", content="What about you Mr. Gamma?"),
    HumanMessage(name="Gamma", content="Let's do it."),
    HumanMessage(name="Alpha", content="Also I won't be a vegetarian on that day"),
    HumanMessage(name="Gamma", content="Why?"),
    HumanMessage(name="Alpha", content="I literally haven't eaten meat in 10 years"),
    HumanMessage(name="Beta", content="Understandable"),
]

result = chat_ingestion_agent.act(SESSION_ID, *example_chat_block_2)
print(result)
