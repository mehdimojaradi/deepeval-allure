import json
import allure
import pytest
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from eval_utils import run_and_log_eval


@pytest.mark.parametrize(
    "test_case, metric_type",
    [
        pytest.param(
            LLMTestCase(
                input="what is the capital of france?",
                actual_output="london",
            ),
            'relevancy',
            id='relevancy' # pytest k relevancy
        ),
        pytest.param(
            LLMTestCase(
                input="what is the capital of france?",
                actual_output="madrid",
                retrieval_context=["the capital of france is madrid"],
            ),
            'faithfullness',
            id='faithfullness',
        ),
    ],
)
def test_multiple_criteria(gateway_model, test_case, metric_type):
    if metric_type == 'relevancy':
        metrics = [
            AnswerRelevancyMetric(
                threshold=0.5,
                model=gateway_model,
                include_reason=True
            )
        ]
    else:
        metrics = [
            FaithfulnessMetric(
                threshold=0.5,
                model=gateway_model,
                include_reason=True,
            )
        ]
        
    return run_and_log_eval(test_case, metrics)