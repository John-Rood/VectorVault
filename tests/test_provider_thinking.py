from types import SimpleNamespace

import pytest

from vectorvault.ai import AnthropicPlatform, GeminiPlatform, GrokPlatform, OpenAIPlatform
from vectorvault.model_catalog import ModelCapabilityError


class OpenAICompletionsRecorder:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="streamed"))])]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="complete"))])


class AnthropicMessagesRecorder:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return [
                SimpleNamespace(
                    type="content_block_delta",
                    delta=SimpleNamespace(type="thinking_delta", thinking="private"),
                ),
                SimpleNamespace(
                    type="content_block_delta",
                    delta=SimpleNamespace(type="text_delta", text="streamed"),
                ),
                SimpleNamespace(type="message_stop"),
            ]
        return SimpleNamespace(content=[
            SimpleNamespace(type="thinking", thinking="private"),
            SimpleNamespace(type="text", text="complete"),
        ])


class GeminiModelsRecorder:
    def __init__(self):
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text="complete")

    def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(text="streamed")]


def _openai_platform():
    recorder = OpenAICompletionsRecorder()
    platform = object.__new__(OpenAIPlatform)
    platform.client = SimpleNamespace(chat=SimpleNamespace(completions=recorder))
    platform.no_temperature_list = []
    platform.no_stream_list = []
    return platform, recorder


def _grok_platform():
    recorder = OpenAICompletionsRecorder()
    platform = object.__new__(GrokPlatform)
    platform.client = SimpleNamespace(chat=SimpleNamespace(completions=recorder))
    return platform, recorder


def _anthropic_platform():
    recorder = AnthropicMessagesRecorder()
    platform = object.__new__(AnthropicPlatform)
    platform.client = SimpleNamespace(messages=recorder)
    platform.no_temperature_list = []
    return platform, recorder


def _gemini_platform():
    recorder = GeminiModelsRecorder()
    platform = object.__new__(GeminiPlatform)
    platform._client_initialized = False
    platform.client = SimpleNamespace(models=recorder)
    platform.get_client = lambda model=None: platform.client
    return platform, recorder


def _dump_gemini_call(call):
    result = {"model": call["model"], "contents": call["contents"]}
    if "config" in call:
        result["config"] = call["config"].model_dump(exclude_none=True, mode="json")
    return result


def test_openai_nonstream_and_stream_emit_exact_reasoning_kwargs():
    platform, recorder = _openai_platform()
    assert platform.make_call([], "gpt-5.6", temperature=0.7, thinking_level="xhigh") == "complete"
    assert list(platform.stream_call([], "gpt-5.6", temperature=0.7, thinking_level="low")) == ["streamed"]
    assert recorder.calls == [
        {"model": "gpt-5.6", "messages": [], "reasoning_effort": "xhigh"},
        {"model": "gpt-5.6", "messages": [], "stream": True, "reasoning_effort": "low"},
    ]


def test_september_2026_new_models_emit_provider_safe_kwargs():
    openai_platform, openai_recorder = _openai_platform()
    assert openai_platform.make_call([], "gpt-6-astra", thinking_level="xhigh") == "complete"
    assert openai_recorder.calls == [{
        "model": "gpt-6-astra", "messages": [], "reasoning_effort": "xhigh"
    }]
    for invalid in ("none", "max"):
        with pytest.raises(ModelCapabilityError):
            openai_platform.make_call([], "gpt-6-astra", thinking_level=invalid)
    assert len(openai_recorder.calls) == 1

    anthropic_platform, anthropic_recorder = _anthropic_platform()
    assert anthropic_platform.make_call([], "claude-fable-5-1", thinking_level="xhigh") == "complete"
    assert anthropic_recorder.calls == [{
        "model": "claude-fable-5-1",
        "messages": [],
        "max_tokens": 8192,
        "output_config": {"effort": "xhigh"},
        "thinking": {"type": "adaptive"},
    }]

    gemini_platform, gemini_recorder = _gemini_platform()
    assert gemini_platform.make_call(
        [], "gemini-3.8-flash", temperature=0.2, thinking_level="low", top_p=0.8, top_k=20
    ) == "complete"
    assert [_dump_gemini_call(call) for call in gemini_recorder.calls] == [{
        "model": "gemini-3.8-flash",
        "contents": [],
        "config": {
            "temperature": 0.2,
            "top_p": 0.8,
            "top_k": 20.0,
            "thinking_config": {"thinking_level": "LOW"},
        },
    }]


def test_xai_nonstream_and_stream_emit_exact_reasoning_kwargs():
    platform, recorder = _grok_platform()
    assert platform.make_call([], "grok-4.5", thinking_level="medium") == "complete"
    assert list(platform.stream_call([], "grok-4.5", thinking_level="high")) == ["streamed"]
    assert recorder.calls == [
        {"model": "grok-4.5", "messages": [], "reasoning_effort": "medium"},
        {"model": "grok-4.5", "messages": [], "stream": True, "reasoning_effort": "high"},
    ]


def test_anthropic_nonstream_and_stream_emit_exact_effort_and_adaptive_kwargs():
    platform, recorder = _anthropic_platform()
    assert platform.make_call([], "claude-opus-5", temperature=0.5, thinking_level="xhigh") == "complete"
    assert list(platform.stream_call([], "claude-opus-5", temperature=0.5, thinking_level="low")) == ["streamed"]
    assert recorder.calls == [
        {
            "model": "claude-opus-5",
            "messages": [],
            "max_tokens": 8192,
            "output_config": {"effort": "xhigh"},
            "thinking": {"type": "adaptive"},
        },
        {
            "model": "claude-opus-5",
            "messages": [],
            "max_tokens": 8192,
            "stream": True,
            "output_config": {"effort": "low"},
            "thinking": {"type": "adaptive"},
        },
    ]


@pytest.mark.parametrize("level", ("minimal", "low", "medium", "high"))
def test_gemini_all_declared_levels_emit_exact_sdk_thinking_config(level):
    platform, recorder = _gemini_platform()
    assert platform.make_call([], "gemini-3.6-flash", thinking_level=level) == "complete"
    assert [_dump_gemini_call(call) for call in recorder.calls] == [
        {
            "model": "gemini-3.6-flash",
            "contents": [],
            "config": {
                "temperature": 0.0,
                "thinking_config": {"thinking_level": level.upper()},
            },
        }
    ]


def test_gemini_stream_emits_exact_sdk_thinking_config():
    platform, recorder = _gemini_platform()
    assert list(platform.stream_call([], "gemini-3.6-flash", thinking_level="high")) == ["streamed"]
    assert [_dump_gemini_call(call) for call in recorder.calls] == [
        {
            "model": "gemini-3.6-flash",
            "contents": [],
            "config": {"temperature": 0.0, "thinking_config": {"thinking_level": "HIGH"}},
        }
    ]


def test_omission_preserves_exact_legacy_kwargs_for_sync_and_stream():
    openai_platform, openai_recorder = _openai_platform()
    grok_platform, grok_recorder = _grok_platform()
    anthropic_platform, anthropic_recorder = _anthropic_platform()
    gemini_platform, gemini_recorder = _gemini_platform()

    openai_platform.make_call([], "gpt-5.6", temperature=0.4)
    list(openai_platform.stream_call([], "gpt-5.6", temperature=0.4))
    grok_platform.make_call([], "grok-4.5", temperature=0.4)
    list(grok_platform.stream_call([], "grok-4.5", temperature=0.4))
    anthropic_platform.make_call([], "claude-opus-5", temperature=0.4)
    list(anthropic_platform.stream_call([], "claude-opus-5", temperature=0.4))
    gemini_platform.make_call([], "gemini-3.6-flash", temperature=0.4)
    list(gemini_platform.stream_call([], "gemini-3.6-flash", temperature=0.4))

    assert openai_recorder.calls == [
        {"model": "gpt-5.6", "messages": [], "temperature": 0.4},
        {"model": "gpt-5.6", "messages": [], "stream": True, "temperature": 0.4},
    ]
    # Grok's historical streaming path intentionally does not send temperature.
    assert grok_recorder.calls == [
        {"model": "grok-4.5", "messages": [], "temperature": 0.4},
        {"model": "grok-4.5", "messages": [], "stream": True},
    ]
    assert anthropic_recorder.calls == [
        {"model": "claude-opus-5", "messages": [], "max_tokens": 8192, "temperature": 0.4},
        {"model": "claude-opus-5", "messages": [], "max_tokens": 8192, "stream": True, "temperature": 0.4},
    ]
    assert [_dump_gemini_call(call) for call in gemini_recorder.calls] == [
        {"model": "gemini-3.6-flash", "contents": [], "config": {"temperature": 0.4}},
        {"model": "gemini-3.6-flash", "contents": [], "config": {"temperature": 0.4}},
    ]


def test_non_thinking_and_unproven_generic_levels_fail_before_sdk_call():
    openai_platform, openai_recorder = _openai_platform()
    gemini_platform, gemini_recorder = _gemini_platform()
    for method in (openai_platform.make_call, openai_platform.stream_call):
        with pytest.raises(ModelCapabilityError):
            method([], "gpt-4o", thinking_level="high")
    for method in (gemini_platform.make_call, gemini_platform.stream_call):
        with pytest.raises(ModelCapabilityError):
            method([], "gemini-2.5-pro", thinking_level="low")
    assert openai_recorder.calls == []
    assert gemini_recorder.calls == []


def test_xai_grok_4_3_reasoning_none_translates_without_sampling_churn():
    platform, recorder = _grok_platform()
    assert platform.make_call([], "grok-4.3", temperature=0.4, thinking_level="none") == "complete"
    assert recorder.calls == [{
        "model": "grok-4.3",
        "messages": [],
        "temperature": 0.4,
        "reasoning_effort": "none",
    }]


def test_august_2026_provider_translation_reaches_exact_sdk_parameters():
    grok_platform, grok_recorder = _grok_platform()
    gemini_platform, gemini_recorder = _gemini_platform()
    assert grok_platform.make_call([], "grok-4.6", thinking_level="xhigh") == "complete"
    assert grok_recorder.calls == [
        {"model": "grok-4.6", "messages": [], "reasoning_effort": "xhigh"}
    ]
    assert gemini_platform.make_call([], "gemini-3.7-flash", thinking_level="low") == "complete"
    assert [_dump_gemini_call(call) for call in gemini_recorder.calls] == [
        {
            "model": "gemini-3.7-flash",
            "contents": [],
            "config": {
                "temperature": 0.0,
                "thinking_config": {"thinking_level": "LOW"},
            },
        }
    ]


def test_september_27_new_models_reach_provider_calls_and_omission_is_noop():
    openai, ocalls = _openai_platform()
    assert openai.make_call([], "gpt-6-sol", thinking_level="none") == "complete"
    assert list(openai.stream_call([], "gpt-6-luna", thinking_level="low")) == ["streamed"]
    assert openai.make_call([], "gpt-6-sol") == "complete"
    assert ocalls.calls == [
        {"model": "gpt-6-sol", "messages": [], "reasoning_effort": "none"},
        {"model": "gpt-6-luna", "messages": [], "stream": True, "reasoning_effort": "low"},
        {"model": "gpt-6-sol", "messages": []},
    ]
    with pytest.raises(ModelCapabilityError):
        openai.make_call([], "gpt-6-luna", thinking_level="max")
    assert len(ocalls.calls) == 3

    claude, ccalls = _anthropic_platform()
    claude.no_temperature_list = ["claude-opus-5-5"]  # Canonical always-adaptive temperature exclusion.
    assert claude.make_call([], "claude-latest", thinking_level="max", temperature=0.4) == "complete"
    assert claude.make_call([], "claude-opus-5-5") == "complete"
    assert ccalls.calls == [
        {"model": "claude-opus-5-5", "messages": [], "max_tokens": 8192,
         "output_config": {"effort": "max"}, "thinking": {"type": "adaptive"}},
        {"model": "claude-opus-5-5", "messages": [], "max_tokens": 8192},
    ]

    grok, gcalls = _grok_platform()
    assert grok.make_call([], "grok-4.7", thinking_level="xhigh") == "complete"
    assert grok.make_call([], "grok-4.7") == "complete"
    assert gcalls.calls == [
        {"model": "grok-4.7", "messages": [], "reasoning_effort": "xhigh"},
        {"model": "grok-4.7", "messages": []},
    ]


def test_october_new_models_stream_nonstream_and_omission_parameter_contracts():
    from vectorvault.ai import ANTHROPIC_NO_TEMPERATURE_LIST, OPENAI_NO_TEMPERATURE_LIST

    openai, openai_recorder = _openai_platform()
    openai.no_temperature_list = OPENAI_NO_TEMPERATURE_LIST
    assert openai.make_call([], 'gpt-6.1-sol', temperature=0.8, thinking_level='xhigh') == 'complete'
    assert list(openai.stream_call([], 'gpt-6.1-sol', temperature=0.8, thinking_level='low')) == ['streamed']
    assert openai.make_call([], 'gpt-6.1-sol', temperature=0.8) == 'complete'
    assert openai_recorder.calls == [
        {'model': 'gpt-6.1-sol', 'messages': [], 'reasoning_effort': 'xhigh'},
        {'model': 'gpt-6.1-sol', 'messages': [], 'stream': True, 'reasoning_effort': 'low'},
        {'model': 'gpt-6.1-sol', 'messages': []},
    ]
    for level in ('none', 'minimal', 'max'):
        with pytest.raises(ModelCapabilityError):
            openai.make_call([], 'gpt-6.1-sol', thinking_level=level)
    assert len(openai_recorder.calls) == 3

    claude, claude_recorder = _anthropic_platform()
    claude.no_temperature_list = ANTHROPIC_NO_TEMPERATURE_LIST
    assert claude.make_call([], 'claude-sonnet-5-5', temperature=0.8, thinking_level='max') == 'complete'
    assert list(claude.stream_call([], 'claude-sonnet-5-5', temperature=0.8, thinking_level='low')) == ['streamed']
    assert claude.make_call([], 'claude-sonnet-5-5', temperature=0.8) == 'complete'
    assert claude_recorder.calls == [
        {'model': 'claude-sonnet-5-5', 'messages': [], 'max_tokens': 8192,
         'output_config': {'effort': 'max'}, 'thinking': {'type': 'adaptive'}},
        {'model': 'claude-sonnet-5-5', 'messages': [], 'max_tokens': 8192, 'stream': True,
         'output_config': {'effort': 'low'}, 'thinking': {'type': 'adaptive'}},
        {'model': 'claude-sonnet-5-5', 'messages': [], 'max_tokens': 8192},
    ]
    with pytest.raises(ModelCapabilityError):
        claude.make_call([], 'claude-sonnet-5-5', thinking_level='none')
    assert len(claude_recorder.calls) == 3


@pytest.mark.parametrize('model', [
    'o3', 'gpt-5-mini', 'gpt-5-nano',
    'gpt-5.4', 'gpt-5.4-mini', 'gpt-5.4-nano',
])
def test_restored_openai_family_stream_nonstream_payloads(model):
    from vectorvault.model_catalog import list_thinking_levels, resolve_model_alias, validate_thinking_level
    platform, recorder = _openai_platform()
    for level in list_thinking_levels(model):
        assert platform.make_call([], model, temperature=.8, thinking_level=level) == 'complete'
        assert list(platform.stream_call([], model, temperature=.8, thinking_level=level)) == ['streamed']
        assert recorder.calls[-2] == {'model': resolve_model_alias(model), 'messages': [], 'reasoning_effort': validate_thinking_level(model, level)}
        assert recorder.calls[-1] == {'model': resolve_model_alias(model), 'messages': [], 'stream': True, 'reasoning_effort': validate_thinking_level(model, level)}
    before=len(recorder.calls)
    with pytest.raises(ModelCapabilityError):
        platform.make_call([], model, thinking_level='max')
    assert len(recorder.calls) == before


def test_restored_gemini_lite_stream_nonstream_payloads():
    from vectorvault.model_catalog import list_thinking_levels
    platform, recorder = _gemini_platform()
    for level in list_thinking_levels('gemini-3.1-flash-lite'):
        assert platform.make_call([], 'gemini-3.1-flash-lite', thinking_level=level) == 'complete'
        assert list(platform.stream_call([], 'gemini-3.1-flash-lite', thinking_level=level)) == ['streamed']
        for call in recorder.calls[-2:]:
            assert _dump_gemini_call(call)['config']['thinking_config'] == {'thinking_level': level.upper()}
            assert call['model'] == 'gemini-3.1-flash-lite'


def test_retired_o4_mini_resolves_to_substitute_and_still_omits_temperature():
    """o4-mini was shut down 2026-10-23; saved flows route to gpt-5.6-terra."""
    from vectorvault.ai import OPENAI_NO_TEMPERATURE_LIST
    platform, recorder = _openai_platform()
    platform.no_temperature_list = OPENAI_NO_TEMPERATURE_LIST
    assert platform.make_call([], 'o4-mini', temperature=.8) == 'complete'
    assert list(platform.stream_call([], 'o4-mini', temperature=.8)) == ['streamed']
    assert recorder.calls == [
        {'model': 'gpt-5.6-terra', 'messages': []},
        {'model': 'gpt-5.6-terra', 'messages': [], 'stream': True},
    ]


@pytest.mark.parametrize('model', [
    'gpt-5-mini','gpt-5-nano','gpt-5.5','gpt-5.6','gpt-5.6-sol','gpt-5.6-terra',
    'gpt-5.6-luna','gpt-6-astra','gpt-6-sol','gpt-6-luna','chat-latest',
])
def test_omitted_thinking_keeps_reasoning_omitted_and_drops_unsupported_sampling(model):
    from vectorvault.ai import LATEST_MODELS_MAP, OPENAI_NO_TEMPERATURE_LIST
    platform, recorder = _openai_platform()
    platform.no_temperature_list = OPENAI_NO_TEMPERATURE_LIST
    assert platform.make_call([], model, temperature=.8) == 'complete'
    assert list(platform.stream_call([], model, temperature=.8)) == ['streamed']
    assert recorder.calls == [
        {'model': LATEST_MODELS_MAP.get(model, model), 'messages': []},
        {'model': LATEST_MODELS_MAP.get(model, model), 'messages': [], 'stream': True},
    ]


@pytest.mark.parametrize('model',['gpt-5.6','gpt-5.6-sol','gpt-5.6-terra','gpt-5.6-luna'])
def test_gpt56_max_now_fails_before_provider_call(model):
    platform,recorder=_openai_platform()
    with pytest.raises(ModelCapabilityError):platform.make_call([], model, thinking_level='max')
    with pytest.raises(ModelCapabilityError):platform.stream_call([], model, thinking_level='max')
    assert recorder.calls == []


def test_grok_stream_ignores_role_finish_usage_and_nontext_chunks():
    platform, recorder = _grok_platform()
    def create(**params):
        recorder.calls.append(params)
        return iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
            SimpleNamespace(choices=[]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='answer'))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=''))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
        ])
    platform.client.chat.completions.create=create
    assert list(platform.stream_call([], 'grok-4.7', thinking_level='xhigh')) == ['answer']


@pytest.mark.parametrize('model,level',[
    ('claude-opus-4-5',None),('claude-opus-4-5','high'),
    ('claude-sonnet-4-6',None),('claude-haiku-4-5',None),
])
def test_anthropic_new_sdk_preserves_native_legacy_sampling_via_extra_body(model,level):
    platform,recorder=_anthropic_platform()
    original_create=recorder.create
    # SDK1.x exposes extra_body but not a temperature keyword. This signature
    # intentionally rejects accidental unsupported keyword passthrough.
    def create(*,model,messages,max_tokens,stream=False,output_config=None,thinking=None,extra_body=None):
        params={'model':model,'messages':messages,'max_tokens':max_tokens}
        if stream:params['stream']=True
        if output_config is not None:params['output_config']=output_config
        if thinking is not None:params['thinking']=thinking
        if extra_body is not None:params['extra_body']=extra_body
        return original_create(**params)
    platform.client.messages.create=create
    assert platform.make_call([],model,temperature=.8,thinking_level=level)=='complete'
    assert list(platform.stream_call([],model,temperature=.8,thinking_level=level))==['streamed']
    for call in recorder.calls:
        assert 'temperature' not in call
        assert call['extra_body']=={'temperature':.8}
        # SDK1-style signature without extra_headers: no header injected.
        assert 'extra_headers' not in call
    if level is not None:
        assert recorder.calls[0]['output_config']=={'effort':level}


def test_anthropic_canonical_sampling_rejection_precedes_sdk_extra_body_bridge():
    from vectorvault.ai import ANTHROPIC_NO_TEMPERATURE_LIST
    platform,recorder=_anthropic_platform()
    platform.no_temperature_list=ANTHROPIC_NO_TEMPERATURE_LIST
    original_create=recorder.create
    def create(*,model,messages,max_tokens,extra_body=None):
        params={'model':model,'messages':messages,'max_tokens':max_tokens}
        if extra_body is not None:params['extra_body']=extra_body
        return original_create(**params)
    platform.client.messages.create=create
    assert platform.make_call([],'claude-sonnet-5-5',temperature=.8)=='complete'
    assert 'extra_body' not in recorder.calls[0]
