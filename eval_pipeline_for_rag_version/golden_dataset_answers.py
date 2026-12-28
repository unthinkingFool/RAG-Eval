import json
from config import config
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from RAG_V1.agents import ask

def golden_dataset_answer_generation():

    # getting the question from the golden dataset
    with open("golden_dataset.jsonl","r",encoding="utf-8") as dataset_file:

        test_cases=[json.loads(line) for line in dataset_file]

    golden_dataset_results=[]

    # running to get the test_cases answer
    for test_case in test_cases:

        question=test_case["question"]
        expected_answer=test_case["expected_answer"]

        rag_result=ask(question)

        print("\nQuestion : ",question)
        print("Answer : ",rag_result["answer"])

        result={
                "question":question,
                "expected_answer":expected_answer,
                "rag_answer":rag_result["answer"],
                "context":rag_result["context"]
            }

        golden_dataset_results.append(result)


    # saving the golden dataset result into a json in the lodal storage
    with open(f"""golden_dataset_answers_{config["version"]}.jsonl""","w",encoding="utf-8") as resultFile:
        for result in golden_dataset_results:
            resultFile.write(json.dumps(result)+"\n")

    print("\nDone Generating Golden Dataset Answers")
