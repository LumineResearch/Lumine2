import os
import unittest
from unittest.mock import patch

from lumine2_client.cli import parse_args
from lumine2_client.model.client import make_model_client, normalize_endpoint


class ModelEndpointTests(unittest.TestCase):
    def test_cli_accepts_root_v1_or_completion_url(self):
        for suffix in ('', '/', '/v1', '/v1/chat/completions'):
            with self.subTest(suffix=suffix):
                expected = 'http://127.0.0.1:8765/model/v1/chat/completions'
                args = parse_args(['--model-api-url', 'http://127.0.0.1:8765/model'+suffix])
                self.assertEqual(expected, args.model_api_url)

    def test_override_only_applies_to_that_client(self):
        with patch.dict(os.environ, {'MODEL_API_URL':'http://127.0.0.1:8000/v1'}):
            with make_model_client(endpoint='http://[::1]:8765') as external:
                self.assertEqual('http://[::1]:8765/v1/chat/completions', external.api_url)
            with make_model_client() as default:
                self.assertEqual('http://127.0.0.1:8000/v1/chat/completions', default.api_url)

    def test_invalid_endpoints_are_rejected(self):
        for value in ('', 'local:8765', 'file:///temp/f', 'http://host:nan', 'http://host:0',
                      'https://user@host', 'https://host?mode=local', 'http://host#section', 'http://two words'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_endpoint(value)


if __name__ == '__main__':
    unittest.main()
