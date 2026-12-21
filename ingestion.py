from agents import IngestionAgent
from infrastructure import create_model

query = "I'm a vegetarian and I want to eat vegetarian-friendly beef wellington. What should I eat?"
model, _ = create_model()

result = IngestionAgent(model=model).act(query)

print(result)
