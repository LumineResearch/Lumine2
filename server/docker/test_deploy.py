import base64
from pathlib import Path
import socket
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

from deploy import Deployment, Project, require_free_port, require_idle, smoke_frame, start, upstream_head
from preflight import DeployError


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.previous = Deployment("a" * 40, "image:old", ["GPU-one"], 8000, "/model", "", "")
        self.candidate = Deployment("b" * 40, "image:new", ["GPU-one", "GPU-two"],
                                    8000, "/model", "", "", "shm")

    def test_default_branch_is_discovered(self):
        revision = "a" * 40
        with patch("deploy.run", return_value=f"ref: refs/heads/trunk\tHEAD\n{revision}\tHEAD"):
            self.assertEqual(upstream_head(), ("trunk", revision))

    def test_tp2_compose_binds_ordered_gpus_and_transport(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Project("sandbox", Path(directory))
            with patch("deploy.run") as run:
                project.compose(self.candidate, "config", "--quiet")
            args, kwargs = run.call_args
        self.assertTrue(any(str(path).endswith("compose.tp2.yaml") for path in args))
        self.assertTrue(any(str(path).endswith("compose.local.yaml") for path in args))
        self.assertEqual(kwargs["env"]["LUMINE_GPU"], "GPU-one")
        self.assertEqual(kwargs["env"]["LUMINE_GPU_2"], "GPU-two")
        self.assertEqual(kwargs["env"]["LUMINE_TP2_TRANSPORT"], "shm")

    def test_active_session_blocks_switch(self):
        project = Mock()
        with patch("deploy.health", return_value={"busy": False, "cached_turns": 1}):
            with self.assertRaises(DeployError):
                start(project, self.candidate, self.previous, Path("."))
        project.compose.assert_not_called()

    def test_failed_inference_rolls_back_even_when_candidate_logs_fail(self):
        project = Mock()
        project.compose.side_effect = [None, None, DeployError("logs unavailable"), None]
        idle = {"busy": False, "cached_turns": 0, "tp_size": 1}
        with patch("deploy.health", side_effect=[idle, {"tp_size": 2}, idle]):
            with patch("deploy.verify_image", side_effect=DeployError("bad inference response")):
                with self.assertRaisesRegex(DeployError, "bad inference response"):
                    start(project, self.candidate, self.previous, Path("."), verify=True)
        self.assertEqual(project.compose.call_args.args[0], self.previous)
        self.assertEqual(project.compose.call_args.args[1], "up")
        project.save.assert_not_called()

    def test_failed_initial_start_removes_container_and_allows_retry(self):
        project = Mock()
        container = {"present": False}

        def compose(_deployment, command, *args):
            if command == "up":
                container["present"] = True
            elif command == "down":
                container["present"] = False

        project.compose.side_effect = compose
        project.containers.side_effect = lambda **_kwargs: "container-id" if container["present"] else ""
        with patch("deploy.require_free_port"):
            with patch("deploy.health", side_effect=[DeployError("startup failed"), {"tp_size": 2}]):
                with self.assertRaisesRegex(DeployError, "startup failed"):
                    start(project, self.candidate, None, Path("."))
                self.assertFalse(container["present"])
                project.save.assert_not_called()
                start(project, self.candidate, None, Path("."))

        down_calls = [call for call in project.compose.call_args_list if call.args[1] == "down"]
        self.assertEqual(len(down_calls), 1)
        self.assertEqual(down_calls[0].args, (self.candidate, "down"))
        project.save.assert_called_once_with(self.candidate)

    def test_health_with_unknown_busy_state_does_not_switch(self):
        with patch("deploy.health", return_value={"cached_turns": 0}):
            with self.assertRaises(DeployError):
                require_idle(8000)

    def test_conflicting_port_is_rejected(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            with self.assertRaisesRegex(DeployError, "port .* unavailable"):
                require_free_port(listener.getsockname()[1])

    def test_candidate_without_deployment_files_is_rejected_before_build(self):
        with tempfile.TemporaryDirectory() as directory, patch("deploy.run") as run:
            project = Project("sandbox", Path(directory))
            with self.assertRaisesRegex(DeployError, "does not contain"):
                project.prepare(Path(directory), "b" * 40)
            run.assert_not_called()

    def test_smoke_frame_is_a_720p_png(self):
        encoded = smoke_frame().split(",", 1)[1]
        frame = base64.b64decode(encoded)
        self.assertEqual(frame[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack(">II", frame[16:24]), (1280, 720))


if __name__ == "__main__":
    unittest.main()
