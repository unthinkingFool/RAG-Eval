from RAG_V1.agents import ask
import json

with open("golden_dataset_northstar.jsonl",encoding="utf-8") as eval_dataset:

    test_cases=[json.loads(line) for line in eval_dataset]
    results=[]

    for test_case in test_cases:

        question=test_case["question"]
        expected_answer=test_case["expected_answer"]

        rag_result=ask(question)
        print("\nquestion : ",question)
        print("answer : ",rag_result["answer"])

        result={
            "question":question,
            "expected_answer":expected_answer,
            "rag_answer":rag_result["answer"],
            "context":rag_result["context"]
        }

        results.append(result)

with open("eval_result_v1","w",encoding="utf-8") as resultFile:
    for result in results:
        resultFile.write(json.dumps(result)+"\n")

print("\nDone evaluating")