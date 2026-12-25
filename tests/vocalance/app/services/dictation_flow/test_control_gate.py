import pytest

from vocalance.app.config.app_config import DictationConfig
from vocalance.app.events.core_events import RecognizedWord
from vocalance.app.services.dictation_flow.control_gate import DictationControlGate, ReleasedAudio, find_control_words

SAMPLE_RATE = 1000  # 2 bytes per millisecond keeps offsets readable


def words(*spec: tuple[str, float, float]) -> list[RecognizedWord]:
    return [RecognizedWord(word=word, start=start, end=end) for word, start, end in spec]


def chunk(label: str) -> bytes:
    return label.encode() * 200  # 100 ms


@pytest.fixture
def gate() -> DictationControlGate:
    return DictationControlGate(DictationConfig(), pre_roll_chunks=2)


def speak(gate: DictationControlGate, labels: str, utterance_id: int) -> list:
    output = []
    for index, label in enumerate(labels):
        closed = utterance_id if index == len(labels) - 1 else None
        output += gate.feed_chunk(chunk(label), SAMPLE_RATE, closed is None, closed)
    return output


def audio(output: list) -> bytes:
    return b"".join(item.pcm_bytes for item in output)


@pytest.mark.parametrize("trigger,action", [("amber", "stop"), ("yellow", "pause"), ("upper", "upper")])
def test_control_word_audio_never_leaves_the_gate(gate, trigger, action):
    assert speak(gate, "abc", 1) == []

    output = gate.resolve(1, words((trigger, 0.0, 0.3)))

    assert output == [ReleasedAudio(pcm_bytes=b"", sample_rate=SAMPLE_RATE, action=action)]


def test_ordinary_speech_is_released_unchanged_after_the_verdict(gate):
    speak(gate, "abc", 1)

    output = gate.resolve(1, words(("hello", 0.0, 0.3)))

    assert audio(output) == chunk("a") + chunk("b") + chunk("c")


def test_modifiers_are_cut_out_from_between_speech_in_spoken_order(gate):
    speak(gate, "abcde", 1)

    output = gate.resolve(
        1, words(("one", 0.0, 0.1), ("upper", 0.1, 0.2), ("two", 0.2, 0.3), ("upper", 0.3, 0.4), ("three", 0.4, 0.5))
    )

    assert [(item.pcm_bytes, item.action) for item in output] == [
        (chunk("a"), "upper"),
        (chunk("c"), "upper"),
        (chunk("e"), None),
    ]


def test_audio_after_a_pending_utterance_waits_for_it(gate):
    speak(gate, "ab", 1)
    later = gate.feed_chunk(chunk("s"), SAMPLE_RATE, False, None) + gate.feed_chunk(chunk("t"), SAMPLE_RATE, False, None)

    assert later == []
    assert audio(gate.resolve(1, [])) == chunk("a") + chunk("b") + chunk("s")


def test_discard_closed_drops_the_trigger_utterance_but_keeps_the_open_one(gate):
    speak(gate, "gg", 1)
    gate.feed_chunk(chunk("h"), SAMPLE_RATE, True, None)

    gate.discard_closed()
    gate.feed_chunk(chunk("i"), SAMPLE_RATE, False, 2)

    assert audio(gate.resolve(2, [])) == chunk("h") + chunk("i")
    assert not gate.busy


def test_a_missing_verdict_does_not_block_later_utterances(gate):
    speak(gate, "ab", 1)
    speak(gate, "cd", 2)

    assert audio(gate.resolve(2, [])) == chunk("a") + chunk("b") + chunk("c") + chunk("d")


@pytest.mark.parametrize(
    "spoken,expected",
    [
        ("the amber lamp", []),
        ("amber", ["stop"]),
        ("yellow fields", []),
        ("stripes on the camelot", []),
        ("camel user name camel", ["camel", "camel"]),
    ],
)
def test_find_control_words_matches_whole_words_only(spoken, expected):
    timed = words(*[(w, i, i + 1) for i, w in enumerate(spoken.split())])

    assert [span.action for span in find_control_words(timed, DictationConfig())] == expected
