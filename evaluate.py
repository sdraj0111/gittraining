from langsmith import Client
from agent import graph
# Evaluation of  agent responses

client = Client()
DATASET = "helpdesk-tests"

if not client.has_dataset(dataset_name=DATASET):
    dataset = client.create_dataset(DATASET)
    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {"inputs": {"question": "Status of INC001?"},
             "outputs": {"keyword": "progress"}},
            {"inputs": {"question": "Status of INC002?"},
             "outputs": {"keyword": "resolved"}},
            {"inputs": {"question": "Status of INC999?"},
             "outputs": {"keyword": "not"}},
        ],
    )


def target(inputs: dict) -> dict:
    result = graph.invoke({"messages": [("user", inputs["question"])]})
    return {"answer": result["messages"][-1].text}


def has_keyword(outputs: dict, reference_outputs: dict) -> bool:
    return reference_outputs["keyword"] in outputs["answer"].lower()


client.evaluate(
    target,
    data=DATASET,
    evaluators=[has_keyword],
    experiment_prefix="helpdesk",
)