import json
from config import config

from deepeval.metrics import AnswerRelevancyMetric,GEval,ContextualRelevancyMetric,FaithfulnessMetric
from deepeval.test_case import LLMTestCase,SingleTurnParams
from deepeval.evaluate import CacheConfig
from deepeval import evaluate

def eval_metrices():
    # loading the golden dataset question answers
    with open(f"""golden_dataset_answers_{config["version"]}.jsonl""","r",encoding="utf-8") as eval_file:
        golden_dataset_answers=[json.loads(line) for line in eval_file]

    # building the test cases for evaluation
    test_cases=[]
    for i,case in enumerate(golden_dataset_answers):

        context=case["context"]

        if isinstance(context,str):
            retrieved_context=[context]
        else:
            retrieved_context=context

        test_case=LLMTestCase(
                input=case["question"],
                actual_output=case["rag_answer"],
                expected_output=case["expected_answer"],
                retrieval_context=retrieved_context
            )

        test_cases.append(test_case)

    # setting up the eval metrices
    answer_relevancy=AnswerRelevancyMetric(threshold=0.7)
    faithfullness=FaithfulnessMetric(threshold=0.7)
    context_relevancy=ContextualRelevancyMetric(threshold=0.7)
    correctness=GEval(
                name="Correctness",
                criteria=(
                    "Determine if the actual answer is factually correct based on the expected annswer"
                ),
                evaluation_params=[
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT
                ],
                threshold=0.7
            )

    # evaluation pipeline
    evaluation_results=evaluate(
        test_cases=test_cases,
        metrics=[
            answer_relevancy,
            faithfullness,
            context_relevancy,
            correctness
        ],
        cache_config=CacheConfig(
            use_cache=False,
            write_cache=False
        )
    )

    # extracting the evaluation results
    evaluated_results=[]

    for i , (original_result,test_result) in enumerate(zip(golden_dataset_answers,evaluation_results.test_results),start=1):
        
        answer_relevancy_score=None
        faithfullness_score=None
        context_relevancy_score=None
        correctness_score=None

        for metric in test_result.metrics_data or []:

            metric_name=metric.name.strip().lower()

            if metric_name=="answer relevancy":
                answer_relevancy_score=metric.score
            elif metric_name=="faithfulness":
                faithfullness_score=metric.score
            elif metric_name.startswith("correctness"):
                correctness_score=metric.score
            elif metric_name=="contextual relevancy":
                context_relevancy_score=metric.score


        evaluated_result={
            **original_result,
            "answer_relevancy ":answer_relevancy_score,
            "correctness ":correctness_score,
            "faithfullness ":faithfullness_score,
            "context_relevancy ":context_relevancy_score

        }    

        evaluated_results.append(evaluated_result)

    # saving the evaluated results in local storage
    with open(f"""evaluated_results_{config["version"]}.jsonl""","w",encoding="utf-8") as file:
        for result in evaluated_results:
            file.write(json.dumps(result)+"\n")