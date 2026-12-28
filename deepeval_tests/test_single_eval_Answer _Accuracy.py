from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

test_case=LLMTestCase(
    input="what is the founding year of the company",
    actual_output=("the year is 1900")
)

metric=AnswerRelevancyMetric(threshold=0.7)

metric.measure(test_case=test_case)

print("Score : ",metric.score)
print("Reason : ",metric.reason)
print("Passes or not?: ",metric.is_successful())