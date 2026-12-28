from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase

test_case=LLMTestCase(
    input="",
    actual_output="",
    retrieval_context=["",""]
)

metric=FaithfulnessMetric(threshold=0.7)

metric.measure(test_case=test_case)

print("Score : ",metric.score)
print("Reason : ",metric.reason)
print("Passes or not?: ",metric.is_successful())