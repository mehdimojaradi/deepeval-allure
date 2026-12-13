import json
import allure
from deepeval import assert_test
from deepeval.test_case import SingleTurnParams, LLMTestCase
from deepeval.metrics import GEval, PatternMatchMetric
from eval_utils import run_and_log_eval



@allure.feature("LLM Evaluation")
@allure.title("Verify Mathematical Correctness via Copilot Gateway")
def test_exact_or_match_cases(gateway_model):
    input_prompt = "What is 5 divided by 2?"
    actual_output = "The answer is 2.5."
    expected_output = "2.5"

    # LLM-graded metric using your local Copilot Gateway
    geval_metric = GEval(
        name="Mathematical Correctness",
        criteria="Check if the actual output is mathematically equivalent to the expected output.",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=0.5,
        model=gateway_model,
    )

    # Deterministic regex metric (runs locally without calling the gateway)
    pattern_metric = PatternMatchMetric(
        pattern=r".*2\.5.*",
        ignore_case=True,
        threshold=0.5,
    )

    test_case = LLMTestCase(
        input=input_prompt,
        actual_output=actual_output,
        expected_output=expected_output,
    )

    run_and_log_eval(test_case, [geval_metric, pattern_metric])
