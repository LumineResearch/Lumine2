"""Tests for external --prompt loading and dual-mode snippet assembly."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumine2_client import cli, config


class ExternalPromptTests(unittest.TestCase):
    def test_game_and_prompt_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            cli.parse_args(["--game", "cyberpunk_2077_en", "--prompt", "custom.txt"])

    def test_prompt_lang_normalizes_cn_to_zh(self):
        args = cli.parse_args(["--prompt", "custom.txt", "--prompt-lang", "cn"])
        self.assertEqual(args.prompt_lang, "zh")

    def test_snippet_auto_prepends_canonical_en_header_byte_identically(self):
        official = (cli.GAME_ROOT / "cyberpunk_2077_en.txt").read_text(encoding="utf-8-sig")
        snippet = official.split("**Current game**", 1)[1]
        snippet = "**Current game**" + snippet
        with tempfile.TemporaryDirectory() as directory:
            snippet_path = Path(directory) / "my_game.txt"
            snippet_path.write_text(snippet, encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                loaded_snippet = cli.load_prompt_file(snippet_path, "instant")
                loaded_official = cli.load_prompt("cyberpunk_2077_en", "instant")
        self.assertEqual(loaded_snippet, loaded_official)

    def test_snippet_auto_prepends_canonical_zh_header_byte_identically(self):
        official = (cli.GAME_ROOT / "cyberpunk_2077_cn.txt").read_text(encoding="utf-8-sig")
        snippet = official.split("**当前进行的游戏**", 1)[1]
        snippet = "**当前进行的游戏**" + snippet
        with tempfile.TemporaryDirectory() as directory:
            snippet_path = Path(directory) / "my_cn_game.txt"
            snippet_path.write_text(snippet, encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                loaded_snippet = cli.load_prompt_file(snippet_path, "reasoning")
                loaded_official = cli.load_prompt("cyberpunk_2077_cn", "reasoning")
        self.assertEqual(loaded_snippet, loaded_official)

    def test_full_prompt_with_protocol_header_is_preserved_without_double_header(self):
        raw_body = (
            "Custom research header with <|action_start|>dx dy wheel<|action_end|>\n\n"
            "**Current game**\nTest Game"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "research_en.txt"
            path.write_text(raw_body, encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                template = cli.load_prompt_file(path, "instant")
        self.assertTrue(template.startswith("Custom research header"))
        self.assertEqual(template.count("<|action_start|>"), 1)
        self.assertIn("<instruction>", template)
        prompt = cli.build_system_prompt(template, "test goal")
        self.assertIn("test goal", prompt)

    def test_full_raw_template_with_instruction_placeholder_is_used_verbatim(self):
        raw_template = (
            "Raw <|action_start|>dx dy wheel<|action_end|>\n"
            "Goal: <instruction>"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "verbatim.txt"
            path.write_text(raw_template, encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                template = cli.load_prompt_file(path, "instant")
        self.assertEqual(template, raw_template)
        self.assertEqual(cli.build_system_prompt(template, "solve puzzle"),
                         "Raw <|action_start|>dx dy wheel<|action_end|>\nGoal: solve puzzle")

    def test_external_prompt_works_without_config_entry_or_config_file(self):
        with tempfile.TemporaryDirectory() as directory:
            prompt_path = Path(directory) / "hl2_en.txt"
            prompt_path.write_text("**Current game**\nHalf-Life 2\n", encoding="utf-8")
            args = cli.parse_args(["--prompt", str(prompt_path), "--instruction", "Advance through City 17"])
            self.assertIsNone(cli.select_game(args, cli.list_games()))
            # Even if CONFIG_PATH does not exist (e.g. wheel install in arbitrary cwd),
            # external --prompt still falls back safely to defaults.
            missing_config = Path(directory) / "nonexistent_config.json"
            with patch.object(config, "CONFIG_PATH", missing_config):
                config.apply_config(args, cli.list_games())
            self.assertEqual(args.instruction, "Advance through City 17")
            self.assertIsNone(args.process_name)
            self.assertEqual(args.handoff_release_keys, config.DEFAULT_EXTERNAL_HANDOFF_RELEASE_KEYS)

            # Explicit --process-name override still works cleanly.
            args_with_proc = cli.parse_args(["--prompt", str(prompt_path), "--process-name", "hl2.exe"])
            with patch.object(config, "CONFIG_PATH", missing_config):
                config.apply_config(args_with_proc, cli.list_games())
            self.assertEqual(args_with_proc.process_name, "hl2.exe")

    def test_invalid_game_names_and_missing_prompt_file_are_rejected(self):
        for bad in ("../games/cyberpunk_2077_en", "..", "a/b", "community/portal_1_en"):
            with self.assertRaises(ValueError):
                cli.resolve_game_prompt_path(bad)
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "does_not_exist.txt"
            args = cli.parse_args(["--prompt", str(missing)])
            with self.assertRaises(ValueError):
                cli.select_game(args, cli.list_games())


if __name__ == "__main__":
    unittest.main()
