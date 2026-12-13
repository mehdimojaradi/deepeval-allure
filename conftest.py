from deepeval.models import LocalModel
import pytest

@pytest.fixture(scope='session')
def gateway_model():
    return LocalModel(
        model="auto", 
        base_url="http://localhost:8899/v1",
        api_key="not-needed",
        temperature=0,
    )