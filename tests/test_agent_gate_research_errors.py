"""Research operation failures: refusals written for the Agent pass through; the rest stay private but logged."""
import json
import logging

from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.eval_broker import EvalBrokerError


class Failing:
    def __init__(self, error):
        self.error = error

    def call(self, operation, payload):
        raise self.error


def test_an_evaluation_refusal_reaches_the_agent():
    refusal = EvalBrokerError("the base reference evaluation failed; request it again with retry_failed", "policy")
    response = AgentGateHandler(None, training_action=Failing(refusal)).handle({"op": "train.evaluate"})
    assert response == {"ok": False, "error": {"type": "LeaseRejected", "message": str(refusal), "code": "policy"}}


def test_an_unexpected_failure_stays_private_and_is_logged_for_the_host(caplog):
    gate = AgentGateHandler(None, inference_action=Failing(OSError("/host/private/path unreadable")))
    with caplog.at_level(logging.ERROR, logger="multivac_rsi.agent_gate"):
        response = gate.handle({"op": "infer.submit"})
    assert response["error"]["message"] == "research operation failed; private diagnostics retained"
    assert "/host/private" not in json.dumps(response)
    assert "infer.submit" in caplog.text and "/host/private/path unreadable" in caplog.text
