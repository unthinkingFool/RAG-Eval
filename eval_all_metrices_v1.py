import json

from deepeval.metrics import AnswerRelevancyMetric,GEval,ContextualRelevancyMetric,FaithfulnessMetric
from deepeval.test_case import LLMTestCase,SingleTurnParams

with open("eval_result_v1","r",encoding="utf-8") as eval_file:
    results=[json.loads(line) for line in eval_file]

evaluated_results=[]

for i , result in enumerate(results):
    print(f"\n Evaluating {i} no result")

    test_case=LLMTestCase(
        input=result["question"],
        actual_output=result["rag_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=[result["context"]]
    )

    answer_accuracy=AnswerRelevancyMetric(threshold=0.7)
    faithfullness=FaithfulnessMetric(threshold=0.7)
    context_relevancy=ContextualRelevancyMetric(threshold=0.7)
    correctness=GEval(
            name="Correctness",
            criteria=(
                "Determine is the actual answer is factually correct based on the expected annswer"
            ),
            evaluation_params=[
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT
            ]
        )

    answer_accuracy.measure(test_case)
    correctness.measure(test_case)
    faithfullness.measure(test_case)
    context_relevancy.measure(test_case)

    evaluated_result={
        **result,
        "answer_accuracy ":answer_accuracy.score,
        "correctness ":correctness.score,
        "faithfullness ":faithfullness.score,
        "context_relevancy ":context_relevancy.score

    }

    evaluated_results.append(evaluated_result)


with open("evaluated_results_v1","w",encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result)+"\n")