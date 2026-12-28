from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase , SingleTurnParams
import json
test_case=LLMTestCase(
    input="",
    actual_output="",
    expected_output=""
)

metric=GEval(
    name="Correctness",
    criteria=(
        "Determine is the actual answer is factually correct based on the expected annswer"
    ),
    evaluation_params=[
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ]
)

metric.measure(test_case=test_case)

print("Score : ",metric.score)
print("Reason : ",metric.reason)
