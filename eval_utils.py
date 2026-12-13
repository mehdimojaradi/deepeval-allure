# eval_utils.py
import json
import allure
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import BaseMetric

def run_and_log_eval(test_case: LLMTestCase, metrics: list[BaseMetric]):
    allure.attach(
        json.dumps(
            {
                "input": test_case.input,
                "actual_output": test_case.actual_output,
                "expected_output": test_case.expected_output,
            },
            indent=2,
            ensure_ascii=False,
        ),
        name="LLM Test Case",
        attachment_type=allure.attachment_type.JSON,
    )

    try:
        assert_test(test_case, metrics)
    finally:
        summary = "\n".join(
            f"{m.__class__.__name__}: score={m.score}, success={m.is_successful()}, reason={m.reason}"
            for m in metrics
        )
        allure.attach(summary, name="Metric Scores", attachment_type=allure.attachment_type.TEXT)
