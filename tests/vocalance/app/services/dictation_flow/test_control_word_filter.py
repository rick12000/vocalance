from __future__ import annotations

import pytest

from vocalance.app.config.app_config import DictationConfig
from vocalance.app.config.automation_command_registry import AutomationCommandRegistry
from vocalance.app.config.command_types import ExactMatchCommand, ParameterizedCommand
from vocalance.app.services.command_flow.parsing.text_command_parse import parse_automation_commands
from vocalance.app.services.dictation_flow.postprocess.control_word_filter import (
    active_dictation_control_phrases,
    strip_control_words,
)


class TestSupportsRepeatGating:
    def test_non_repeatable_command_rejects_trailing_number(self) -> None:
        action_map = AutomationCommandRegistry.get_commands_dict()
        # "right click", "minimize", "copy", "save" are non-iterable
        for phrase in ("right click", "minimize", "copy", "save"):
            assert action_map[phrase].supports_repeat is False
            parsed = parse_automation_commands(f"{phrase} three", action_map)
            assert not isinstance(parsed, ParameterizedCommand)

    def test_repeatable_command_accepts_trailing_number(self) -> None:
        action_map = AutomationCommandRegistry.get_commands_dict()
        for phrase in ("down", "right", "enter", "old", "new", "wipe"):
            assert action_map[phrase].supports_repeat is True
            parsed = parse_automation_commands(f"{phrase} three", action_map)
            assert isinstance(parsed, ParameterizedCommand)
            assert parsed.count == 3

    def test_exact_match_preserved_for_non_repeatable(self) -> None:
        action_map = AutomationCommandRegistry.get_commands_dict()
        parsed = parse_automation_commands("right click", action_map)
        assert isinstance(parsed, ExactMatchCommand)
        assert parsed.command_key == "right click"


class TestControlWordFilter:
    def test_active_phrases_exclude_start_words(self) -> None:
        cfg = DictationConfig()
        phrases = active_dictation_control_phrases(cfg)
        assert cfg.stop_trigger in phrases
        assert cfg.pause_trigger in phrases
        assert cfg.modifier_upper_phrase in phrases
        # Start triggers must NOT be stripped during active dictation
        assert cfg.start_trigger not in phrases
        assert cfg.smart_start_trigger not in phrases
        assert cfg.amend_start_trigger not in phrases

    @pytest.mark.parametrize(
        "raw,strip_frags,expected",
        [
            ("hello world amber", True, "hello world"),
            ("hello world amb", True, "hello world"),
            ("hello world ambe", True, "hello world"),
            ("will it transcribe it faster or as fast? amber.", True, "will it transcribe it faster or as fast?"),
            ("tell me what's going on. amber?", True, "tell me what's going on."),
            ("VAT import tax, amber.", True, "VAT import tax,"),
            ("provide a succinct report, amber.", True, "provide a succinct report,"),
            ("a bit much to expect. amber?", True, "a bit much to expect."),
            ("heuristic post processing logic. amber?", True, "heuristic post processing logic."),
            ("So account for that,.", True, "So account for that,"),
            ("quickly spoken sentence.?", True, "quickly spoken sentence?"),
            ("wait a second...", True, "wait a second..."),
            ("hello upper world upper.", False, "hello world."),
            ("yes. upper.", False, "yes."),
            ("press green to start amber", True, "press green to start"),
        ],
    )
    def test_strip_control_words_and_trailing_fragments(self, raw: str, strip_frags: bool, expected: str) -> None:
        cfg = DictationConfig()
        phrases = active_dictation_control_phrases(cfg)
        out = strip_control_words(
            raw,
            phrases,
            (cfg.stop_trigger, cfg.pause_trigger),
            strip_trailing_fragments=strip_frags,
        )
        assert out == expected
