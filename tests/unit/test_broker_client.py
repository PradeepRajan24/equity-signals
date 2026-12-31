"""Unit tests for broker client errors and protocol."""

import pytest

from src.data.broker_client import BrokerAuthError, BrokerDataError, BrokerError, BrokerRateLimitError


class TestBrokerErrors:
    def test_broker_auth_error_is_broker_error(self):
        err = BrokerAuthError("auth failed")
        assert isinstance(err, BrokerError)

    def test_broker_rate_limit_error_is_broker_error(self):
        err = BrokerRateLimitError("rate limited")
        assert isinstance(err, BrokerError)

    def test_broker_data_error_is_broker_error(self):
        err = BrokerDataError("bad data")
        assert isinstance(err, BrokerError)

    def test_broker_auth_error_message(self):
        err = BrokerAuthError("Kite TOTP failed")
        assert "Kite TOTP failed" in str(err)

    def test_broker_error_can_chain_cause(self):
        cause = ValueError("underlying cause")
        err = BrokerAuthError("wrapped")
        err.__cause__ = cause
        assert err.__cause__ is cause
