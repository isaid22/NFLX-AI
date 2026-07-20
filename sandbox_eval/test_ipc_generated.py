import pytest
from ipc_modified_test import notify_with_retry

class MockSocketSystem:
    def __init__(self, fail_count=5):
        self.fail_count = fail_count
        self.attempts = 0
        
    def connect_and_send(self, msg):
        self.attempts += 1
        if self.attempts <= self.fail_count:
            raise ConnectionError("Network transport layer handshake failed.")
        return "ACK"

def test_retry_mechanism_exhaustion():
    mock_sys = MockSocketSystem(fail_count=5)
    result = notify_with_retry(mock_sys, "test_payload")
    assert result is False, "Should return False when retries are entirely exhausted"
    assert mock_sys.attempts == 3, f"Expected exactly 3 retry loop boundaries, got {mock_sys.attempts}"

def test_retry_mechanism_recovery():
    mock_sys = MockSocketSystem(fail_count=2)
    result = notify_with_retry(mock_sys, "test_payload")
    assert result is True, "Should return True if it recovers within retry limits"
    assert mock_sys.attempts == 3, f"Expected exactly 3 total attempts for a 3rd-try recovery"