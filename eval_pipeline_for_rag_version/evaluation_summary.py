import json
from config import config
from statistics import mean

VERSION=config["version"]
threshold=config["threshold"]

def summary():

    # loading the eval results
    with open(f"evaluated_results_{VERSION}.jsonl","r",encoding="utf-8") as eval_file:
        results=[json.loads(line) for line in eval_file]

    metrices=[
        "answer_relevancy",
        "faithfulness",
        "context_relevancy",
        "correctness"
    ]

    summary=[]
    summary.append(config)

    print("--------------------------------------------------------")
    print(F"---------- Rag Eval Metrices {VERSION} -----------------")
    print("--------------------------------------------------------")
    for metric in metrices:
        scores = [result[metric] for result in results]
        average_score = mean(scores)

        passed = sum(score>=threshold for score in scores)
        failed = len(scores)-passed

        pass_rate = passed / len(scores) * 100

        print(metric.replace("_", " ").title())
        print(f"Average Score: {average_score:.2f}")
        print(f"Passed       : {passed}/{len(scores)}")
        print(f"Failed       : {failed}/{len(scores)}")
        print(f"Pass RAte    : {pass_rate:.1f}%")
        print()

        summary_metric={
            "Metric Name ":metric.replace("_", " ").title(),
            "Average Score ":average_score,
            "Passed ":(passed)/len(scores),
            "Failed ": (failed)/len(scores),
            "Pass Rate ": pass_rate
        }

        summary.append(summary_metric)

    # storing the summary to local storage
    with open(f"Eval_Summary_for_{VERSION}.jsonl","w",encoding="utf-8") as file:
        for summ in summary:
            file.write(json.dumps(summ)+"\n")
