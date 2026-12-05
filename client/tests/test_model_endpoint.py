import os
from pathlib import Path
from tempfile import TemporaryDirectory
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


    def test_reverse_proxy_mount_and_authorized_sibling_routes(self):
        mount = 'https://example.test/proxy/v1/chat/completions/lumine'
        health = dict(reasoning=False, force_thinking_steps=-1, action_window_frames=120, max_len=131072)
        with patch.dict(os.environ, {'MODEL_API_KEY':'test-key'}), TemporaryDirectory() as directory:
            with make_model_client(endpoint=mount) as client, patch.object(client, '_request') as request:
                request.return_value.json.return_value = health
                self.assertEqual(client.check_server_config(log_path=Path(directory)/'client'), health)
                request.assert_called_once_with('get', mount+'/health',
                                                headers={'Authorization':'Bearer test-key'}, timeout=60.0)
                request.reset_mock()
                client.reset()
                request.assert_called_once_with('post', mount+'/reset',
                                                headers={'Authorization':'Bearer test-key'}, timeout=10)


if __name__ == '__main__':
    unittest.main()
