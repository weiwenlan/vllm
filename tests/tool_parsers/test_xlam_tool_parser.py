# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Generator

import pytest

from tests.tool_parsers.utils import StreamingToolReconstructor, get_function_delta
from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.abstract_parser import DelegatingParser
from vllm.tokenizers import TokenizerLike, get_tokenizer
from vllm.tokenizers.detokenizer_utils import detokenize_incrementally
from vllm.tool_parsers.xlam_tool_parser import xLAMToolParser

# Use a common model that is likely to be available
MODEL = "Salesforce/Llama-xLAM-2-8B-fc-r"


@pytest.fixture(scope="module")
def xlam_tokenizer():
    return get_tokenizer(tokenizer_name=MODEL)


@pytest.fixture
def xlam_tool_parser(xlam_tokenizer):
    return xLAMToolParser(xlam_tokenizer)


def assert_tool_calls(
    actual_tool_calls: list[ToolCall], expected_tool_calls: list[ToolCall]
):
    assert len(actual_tool_calls) == len(expected_tool_calls)

    for actual_tool_call, expected_tool_call in zip(
        actual_tool_calls, expected_tool_calls
    ):
        assert isinstance(actual_tool_call.id, str)
        assert len(actual_tool_call.id) > 16

        assert actual_tool_call.type == "function"
        assert actual_tool_call.function == expected_tool_call.function


def stream_delta_message_generator(
    xlam_tool_parser: xLAMToolParser,
    xlam_tokenizer: TokenizerLike,
    model_output: str,
    request: ChatCompletionRequest | None = None,
) -> Generator[DeltaMessage, None, None]:
    all_token_ids = xlam_tokenizer.encode(model_output, add_special_tokens=False)

    previous_text = ""
    previous_tokens = None
    prefix_offset = 0
    read_offset = 0
    for i, delta_token in enumerate(all_token_ids):
        delta_token_ids = [delta_token]
        previous_token_ids = all_token_ids[:i]
        current_token_ids = all_token_ids[: i + 1]

        (new_tokens, delta_text, new_prefix_offset, new_read_offset) = (
            detokenize_incrementally(
                tokenizer=xlam_tokenizer,
                all_input_ids=current_token_ids,
                prev_tokens=previous_tokens,
                prefix_offset=prefix_offset,
                read_offset=read_offset,
                skip_special_tokens=False,
                spaces_between_special_tokens=True,
            )
        )

        current_text = previous_text + delta_text

        delta_message = xlam_tool_parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request=request,
        )
        if delta_message:
            yield delta_message

        previous_text = current_text
        previous_tokens = (
            previous_tokens + new_tokens if previous_tokens else new_tokens
        )
        prefix_offset = new_prefix_offset
        read_offset = new_read_offset


def test_extract_tool_calls_no_tools(xlam_tool_parser):
    model_output = "This is a test"
    extracted_tool_calls = xlam_tool_parser.extract_tool_calls(
        model_output, request=None
    )
    assert not extracted_tool_calls.tools_called
    assert extracted_tool_calls.tool_calls == []
    assert extracted_tool_calls.content == model_output


@pytest.mark.parametrize(
    ids=[
        "parallel_tool_calls",
        "single_tool_with_think_tag",
        "single_tool_with_json_code_block",
        "single_tool_with_tool_calls_tag",
        "single_tool_with_tool_call_xml_tags",
    ],
    argnames=["model_output", "expected_tool_calls", "expected_content"],
    argvalues=[
        (
            """[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}, {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                ),
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Orlando",
                                "state": "FL",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                ),
            ],
            None,
        ),
        (
            """<think>I'll help you with that.</think>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "<think>I'll help you with that.</think>",
        ),
        (
            """I'll help you with that.\n```json\n[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]\n```""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "I'll help you with that.",
        ),
        (
            """I'll check the weather for you.[TOOL_CALLS][{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "I'll check the weather for you.",
        ),
        (
            """I'll help you check the weather.<tool_call>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]</tool_call>""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "I'll help you check the weather.",
        ),
    ],
)
def test_extract_tool_calls(
    xlam_tool_parser, model_output, expected_tool_calls, expected_content
):
    extracted_tool_calls = xlam_tool_parser.extract_tool_calls(
        model_output, request=None
    )
    assert extracted_tool_calls.tools_called

    assert_tool_calls(extracted_tool_calls.tool_calls, expected_tool_calls)

    assert extracted_tool_calls.content == expected_content


@pytest.mark.parametrize(
    ids=["list_structured_tool_call"],
    argnames=["model_output", "expected_tool_calls", "expected_content"],
    argvalues=[
        (
            """[{"name": "get_current_weather", "arguments": {"city": "Seattle", "state": "WA", "unit": "celsius"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Seattle",
                                "state": "WA",
                                "unit": "celsius",
                            }
                        ),
                    )
                )
            ],
            None,
        ),
    ],
)
def test_extract_tool_calls_list_structure(
    xlam_tool_parser, model_output, expected_tool_calls, expected_content
):
    """Test extraction of tool calls when the model outputs a list-structured tool call."""  # noqa: E501
    extracted_tool_calls = xlam_tool_parser.extract_tool_calls(
        model_output, request=None
    )
    assert extracted_tool_calls.tools_called

    assert_tool_calls(extracted_tool_calls.tool_calls, expected_tool_calls)

    assert extracted_tool_calls.content == expected_content


# Test for preprocess_model_output method
def test_preprocess_model_output(xlam_tool_parser):
    # Test with list structure
    model_output = (
        """[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]"""  # noqa: E501
    )
    content, potential_tool_calls = xlam_tool_parser.preprocess_model_output(
        model_output
    )
    assert content is None
    assert potential_tool_calls == model_output

    # Test with thinking tag
    model_output = """<think>I'll help you with that.</think>[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]"""  # noqa: E501
    content, potential_tool_calls = xlam_tool_parser.preprocess_model_output(
        model_output
    )
    assert content == "<think>I'll help you with that.</think>"
    assert (
        potential_tool_calls
        == '[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]'
    )

    # Test with JSON code block
    model_output = """I'll help you with that.
```json
[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]
```"""
    content, potential_tool_calls = xlam_tool_parser.preprocess_model_output(
        model_output
    )
    assert content == "I'll help you with that."
    assert "get_current_weather" in potential_tool_calls

    # Test with no tool calls
    model_output = """I'll help you with that."""
    content, potential_tool_calls = xlam_tool_parser.preprocess_model_output(
        model_output
    )
    assert content == model_output
    assert potential_tool_calls is None


# Simulate streaming to test extract_tool_calls_streaming
def test_streaming_with_list_structure(xlam_tool_parser):
    # Reset streaming state
    xlam_tool_parser.prev_tool_calls = []
    xlam_tool_parser.current_tools_sent = []
    xlam_tool_parser.streamed_args = []
    xlam_tool_parser.current_tool_id = -1

    # Simulate receiving a message with list structure
    current_text = (
        """[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]"""  # noqa: E501
    )

    # First call to set up the tool
    xlam_tool_parser.extract_tool_calls_streaming(
        previous_text="",
        current_text=current_text,
        delta_text="]",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
        request=None,
    )

    # Make sure the tool is set up correctly
    assert xlam_tool_parser.current_tool_id >= 0, "Tool index should be initialized"

    # Manually set up the state for sending the tool name
    xlam_tool_parser.current_tools_sent = [False]

    # Call to send the function name
    result = xlam_tool_parser.extract_tool_calls_streaming(
        previous_text=current_text,
        current_text=current_text,
        delta_text="",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
        request=None,
    )

    # Check that we get a result with the proper tool call
    if result is not None:
        assert hasattr(result, "tool_calls")
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "get_current_weather"


@pytest.mark.parametrize(
    ids=[
        "parallel_tool_calls",
        "single_tool_with_think_tag",
        "single_tool_with_json_code_block",
        "single_tool_with_tool_calls_tag",
        "single_tool_with_tool_call_xml_tags",
    ],
    argnames=["model_output", "expected_tool_calls", "expected_content"],
    argvalues=[
        (
            """[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}, {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                ),
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Orlando",
                                "state": "FL",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                ),
            ],
            "",
        ),
        (
            """<think>I'll help you with that.</think>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "<think>I'll help you with that.</think>",
        ),
        (
            """```json\n[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]\n```""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "",
        ),
        (
            """[TOOL_CALLS][{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "",
        ),
        (
            """I can help with that.<tool_call>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]</tool_call>""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "I can help with that.",
        ),
    ],
)
def test_extract_tool_calls_streaming_incremental(
    xlam_tool_parser,
    xlam_tokenizer,
    model_output,
    expected_tool_calls,
    expected_content,
):
    """Verify the XLAM Parser streaming behavior by verifying each chunk is as expected."""  # noqa: E501
    request = ChatCompletionRequest(model=MODEL, messages=[])

    chunks = []
    for delta_message in stream_delta_message_generator(
        xlam_tool_parser, xlam_tokenizer, model_output, request
    ):
        chunks.append(delta_message)

    # Should have multiple chunks
    assert len(chunks) >= 3

    # Should have a chunk with tool header (id, name, type) for the first tool call
    header_found = False
    expected_first_tool = expected_tool_calls[0]
    for chunk in chunks:
        if chunk.tool_calls and chunk.tool_calls[0].id:
            header_found = True
            assert chunk.tool_calls[0].function is not None
            assert (
                chunk.tool_calls[0].function.name == expected_first_tool.function.name
            )
            assert chunk.tool_calls[0].type == "function"
            # Arguments may be empty initially or None
            if chunk.tool_calls[0].function.arguments is not None:
                # If present, should be empty string initially
                assert chunk.tool_calls[0].function.arguments == ""
            break
    assert header_found

    # Should have chunks with incremental arguments
    arg_chunks = []
    for chunk in chunks:
        if not chunk.tool_calls:
            continue
        assert chunk.tool_calls[0].function is not None
        if (
            chunk.tool_calls[0].function.arguments
            and chunk.tool_calls[0].function.arguments != ""
            and chunk.tool_calls[0].index
            == 0  # Only collect arguments from the first tool call
        ):
            arg_chunks.append(chunk.tool_calls[0].function.arguments)

    # Arguments should be streamed incrementally
    assert len(arg_chunks) > 1

    # Concatenated arguments should form valid JSON for the first tool call
    full_args = "".join(arg_chunks)
    parsed_args = json.loads(full_args)
    expected_args = json.loads(expected_first_tool.function.arguments)
    assert parsed_args == expected_args


@pytest.mark.parametrize("streaming", [False, True])
def test_extract_tool_calls_non_ascii(xlam_tool_parser, xlam_tokenizer, streaming):
    # Use parallel tool calls so the streaming path re-serializes arguments
    # (the ensure_ascii fix only runs when tool_count > 1).
    model_output = """[{"name": "get_current_weather", "arguments": {"city": "北京"}}, {"name": "get_current_weather", "arguments": {"city": "上海"}}]"""  # noqa: E501

    if streaming:
        request = ChatCompletionRequest(model=MODEL, messages=[])
        arg_chunks: list[str] = []
        for delta in stream_delta_message_generator(
            xlam_tool_parser, xlam_tokenizer, model_output, request
        ):
            if not delta.tool_calls:
                continue
            arguments = get_function_delta(delta.tool_calls[0]).arguments
            if arguments:
                arg_chunks.append(arguments)
        args = "".join(arg_chunks)
    else:
        extracted = xlam_tool_parser.extract_tool_calls(model_output, request=None)
        args = "".join(tc.function.arguments for tc in extracted.tool_calls)

    assert "北京" in args
    assert "\\u" not in args


# Model outputs streamed with several tokens per delta, as speculative
# decoding (MTP, EAGLE) or --stream-interval > 1 produce them.
MULTI_TOKEN_OUTPUTS = {
    "single_tool": """[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
    "parallel_tool_calls": """[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}, {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}]""",  # noqa: E501
    "three_tools_last_empty": """[{"name": "get_current_weather", "arguments": {"city": "Paris"}}, {"name": "get_current_weather", "arguments": {"city": "London"}}, {"name": "get_time", "arguments": {}}]""",  # noqa: E501
    "nested_compact": """[{"name":"book_flight","arguments":{"from":"SFO","to":"JFK","passenger":{"first":"Ada","seats":2}}}]""",  # noqa: E501
    "unicode_parallel": """[{"name": "get_current_weather", "arguments": {"city": "北京"}}, {"name": "get_current_weather", "arguments": {"city": "上海"}}]""",  # noqa: E501
    "empty_arguments": """[{"name": "get_time", "arguments": {}}]""",
    "think_tag": """<think>I'll help you with that.</think>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
    "tool_calls_tag": """[TOOL_CALLS][{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
    "tool_call_xml_tags": """I can help with that.<tool_call>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]</tool_call>""",  # noqa: E501
}

# 1 is the control; 10_000 delivers the whole output in a single delta.
TOKENS_PER_DELTA = [1, 2, 3, 4, 5, 8, 16, 10_000]


def multi_token_deltas(
    tokenizer: TokenizerLike, model_output: str, tokens_per_delta: int
) -> list[tuple[str, list[int]]]:
    """Split model_output into (delta_text, delta_token_ids) pairs that carry
    tokens_per_delta tokens each, detokenized incrementally like the engine."""
    token_ids = tokenizer.encode(model_output, add_special_tokens=False)
    texts: list[str] = []
    prev_tokens = None
    prefix_offset = read_offset = 0
    for i in range(len(token_ids)):
        new_tokens, text, prefix_offset, read_offset = detokenize_incrementally(
            tokenizer=tokenizer,
            all_input_ids=token_ids[: i + 1],
            prev_tokens=prev_tokens,
            prefix_offset=prefix_offset,
            read_offset=read_offset,
            skip_special_tokens=False,
            spaces_between_special_tokens=True,
        )
        prev_tokens = prev_tokens + new_tokens if prev_tokens else new_tokens
        texts.append(text)
    return [
        (
            "".join(texts[i : i + tokens_per_delta]),
            token_ids[i : i + tokens_per_delta],
        )
        for i in range(0, len(token_ids), tokens_per_delta)
    ]


def assert_same_tool_calls_as_non_streaming(
    streamed: list[ToolCall], model_output: str, tokenizer: TokenizerLike
):
    expected = xLAMToolParser(tokenizer).extract_tool_calls(model_output, None)
    assert expected.tools_called
    assert [call.function.name for call in streamed] == [
        call.function.name for call in expected.tool_calls
    ]
    for call, expected_call in zip(streamed, expected.tool_calls):
        # Every streamed arguments string must be valid JSON on its own.
        assert json.loads(call.function.arguments) == json.loads(
            expected_call.function.arguments
        ), call.function.arguments


@pytest.mark.parametrize("tokens_per_delta", TOKENS_PER_DELTA)
@pytest.mark.parametrize(
    "model_output", MULTI_TOKEN_OUTPUTS.values(), ids=MULTI_TOKEN_OUTPUTS.keys()
)
def test_streaming_multi_token_deltas_match_non_streaming(
    xlam_tool_parser, xlam_tokenizer, model_output, tokens_per_delta
):
    request = ChatCompletionRequest(model=MODEL, messages=[])
    reconstructor = StreamingToolReconstructor(assert_one_tool_per_delta=False)
    previous_text = ""
    previous_token_ids: list[int] = []
    for delta_text, delta_token_ids in multi_token_deltas(
        xlam_tokenizer, model_output, tokens_per_delta
    ):
        current_text = previous_text + delta_text
        current_token_ids = previous_token_ids + delta_token_ids
        delta = xlam_tool_parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request=request,
        )
        if delta is not None and (delta.content is not None or delta.tool_calls):
            reconstructor.append_delta(delta)
        previous_text = current_text
        previous_token_ids = current_token_ids

    assert_same_tool_calls_as_non_streaming(
        reconstructor.tool_calls, model_output, xlam_tokenizer
    )


@pytest.mark.parametrize("tokens_per_delta", TOKENS_PER_DELTA)
@pytest.mark.parametrize(
    "model_output",
    [MULTI_TOKEN_OUTPUTS[k] for k in ("single_tool", "parallel_tool_calls")],
    ids=["single_tool", "parallel_tool_calls"],
)
def test_parse_delta_multi_token_deltas_match_non_streaming(
    xlam_tokenizer, model_output, tokens_per_delta
):
    """Same check through DelegatingParser.parse_delta, which also appends
    any arguments the tool parser reports as unstreamed to the last delta."""
    streamed = stream_through_parse_delta(
        xlam_tokenizer, model_output, tokens_per_delta, ["get_current_weather"]
    )
    assert_same_tool_calls_as_non_streaming(streamed, model_output, xlam_tokenizer)


def stream_through_parse_delta(
    tokenizer: TokenizerLike,
    model_output: str,
    tokens_per_delta: int,
    tool_names: list[str],
    separate_finish: bool = False,
) -> list[ToolCall]:
    """Stream model_output through DelegatingParser.parse_delta. The finish
    flag is set on the last delta, or on an extra empty delta."""

    class XLAMParser(DelegatingParser):
        tool_parser_cls = xLAMToolParser

    parser = XLAMParser(tokenizer)
    request = ChatCompletionRequest(
        model=MODEL,
        messages=[],
        tool_choice="auto",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name in dict.fromkeys(tool_names)
        ],
    )
    reconstructor = StreamingToolReconstructor(assert_one_tool_per_delta=False)
    deltas = multi_token_deltas(tokenizer, model_output, tokens_per_delta)
    if separate_finish:
        deltas.append(("", []))
    for i, (delta_text, delta_token_ids) in enumerate(deltas):
        delta = parser.parse_delta(
            delta_text,
            delta_token_ids,
            request,
            prompt_token_ids=[] if i == 0 else None,
            finished=i == len(deltas) - 1,
        )
        if delta is not None and (delta.content is not None or delta.tool_calls):
            reconstructor.append_delta(delta)
    return reconstructor.tool_calls


# Tool calls with an argument that is itself called "name". Only the "name"
# keys of the call objects name a tool, at any chunking.
NAME_ARGUMENT_CALLS = {
    "alone": [("add_user", {"name": "Bob"})],
    "first": [("add_user", {"name": "Bob", "age": 3, "admin": True})],
    "last": [("add_user", {"age": 3, "admin": False, "name": "Bob"})],
    "nested": [("add_users", {"team": {"name": "core"}, "users": [{"name": "Bob"}]})],
    "string_value": [("log", {"text": '"name": "x"', "level": 2})],
    "two_calls_first": [
        ("add_user", {"name": "Bob"}),
        ("get_weather", {"city": "Paris"}),
    ],
    "two_calls_second": [
        ("get_weather", {"city": "Paris"}),
        ("add_user", {"name": "Bob"}),
    ],
    "three_calls": [
        ("add_user", {"name": "Bob"}),
        ("rename", {"old": {"name": "Ann"}, "name": "Cy"}),
        ("add_user", {"age": 3, "name": "Dee"}),
    ],
}


@pytest.mark.parametrize("separate_finish", [False, True], ids=["last", "separate"])
@pytest.mark.parametrize("tokens_per_delta", [1, 2, 3, 5, 8, 10_000])
@pytest.mark.parametrize(
    "calls", NAME_ARGUMENT_CALLS.values(), ids=NAME_ARGUMENT_CALLS.keys()
)
def test_parse_delta_argument_called_name(
    xlam_tokenizer, calls, tokens_per_delta, separate_finish
):
    model_output = json.dumps([{"name": n, "arguments": a} for n, a in calls])
    streamed = stream_through_parse_delta(
        xlam_tokenizer,
        model_output,
        tokens_per_delta,
        [name for name, _ in calls],
        separate_finish,
    )
    assert [
        (call.function.name, json.loads(call.function.arguments)) for call in streamed
    ] == calls
    assert_same_tool_calls_as_non_streaming(streamed, model_output, xlam_tokenizer)
