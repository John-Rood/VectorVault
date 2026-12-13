"""November 22, 2026: GPT-6.2 Astra/Sol, Gemini 4 Neon, xAI grok-build-0.1 end of life."""
import pytest

from vectorvault.ai import (
    LATEST_MODELS_MAP,
    MODEL_METADATA,
    OPENAI_IMG_CAPABLE,
    OPENAI_NO_TEMPERATURE_LIST,
    GEMINI_MULTIMODAL_MODELS,
    GEMINI_THINKING_MODELS,
    get_all_models,
    get_front_models,
)
from vectorvault.model_catalog import (
    ModelCapabilityError,
    default_thinking_level,
    get_model_capability,
    list_thinking_levels,
    load_model_catalog,
    resolve_model_alias,
    serialize_model_catalog,
    translate_thinking_level,
    validate_thinking_level,
)
from test_provider_thinking import (
    _dump_gemini_call, _gemini_platform, _grok_platform, _openai_platform,
)

GPT_62 = {'gpt-6.2-astra': '2026-05-18', 'gpt-6.2-sol': '2026-06-01'}
OPENAI_LEVELS = ['low', 'medium', 'high', 'xhigh']
NEON = 'gemini-4-neon'
NEON_LEVELS = ['low', 'medium', 'high', 'xhigh']
RETIRED_XAI = ['grok-build-0.1', 'grok-code-fast', 'grok-code-fast-1', 'grok-code-fast-1-0825']


def test_catalog_version_defaults_and_counts():
    catalog = load_model_catalog()
    assert catalog['catalog_version'] == catalog['catalog_date'] == '2026-12-13'
    # New models are explicit choices; no existing flow or default moves.
    assert catalog['defaults'] == {
        'openai': 'gpt-6-astra', 'anthropic': 'claude-opus-5-5',
        'grok': 'grok-4.7', 'gemini': 'gemini-3.8-flash',
    }
    assert resolve_model_alias('gemini-latest') == 'gemini-3.8-flash'
    assert resolve_model_alias('grok-latest') == 'grok-4.3'
    current = serialize_model_catalog(frontend=True)['models']
    assert len(current) == 49  # includes the synthetic "default" row
    assert len(serialize_model_catalog(frontend=False)['models']) == 124


@pytest.mark.parametrize('model,cutoff', sorted(GPT_62.items()))
def test_gpt_6_2_limits_levels_and_lists(model, cutoff):
    assert get_front_models()[model] == 1_050_000
    capability = get_model_capability(model)
    metadata = capability['metadata']
    assert capability['provider'] == 'openai'
    assert capability['resolved_model'] == model
    assert metadata['max_input_tokens'] == 922_000
    assert metadata['max_output_tokens'] == 128_000
    assert metadata['released'] == '2026-11-17'
    assert metadata['knowledge_cutoff'] == cutoff
    assert metadata['release_stage'] == 'stable'
    assert metadata['modalities'] == {'input': ['text', 'image'], 'output': ['text']}
    assert model in OPENAI_IMG_CAPABLE
    assert model in OPENAI_NO_TEMPERATURE_LIST
    assert list_thinking_levels(model) == OPENAI_LEVELS
    assert default_thinking_level(model) == 'medium'
    assert validate_thinking_level(model, None) is None
    assert translate_thinking_level(model, None) == {}
    for level in OPENAI_LEVELS:
        assert translate_thinking_level(model, level) == {'reasoning_effort': level}
    for rejected in ('none', 'minimal', 'max', 'bogus'):
        with pytest.raises(ModelCapabilityError):
            validate_thinking_level(model, rejected)


@pytest.mark.parametrize('model', sorted(GPT_62))
def test_gpt_6_2_payloads_omit_sampling_and_fail_before_sdk(model):
    platform, recorder = _openai_platform()
    platform.no_temperature_list = OPENAI_NO_TEMPERATURE_LIST
    assert platform.make_call([], model, temperature=.7) == 'complete'
    assert platform.make_call([], model, temperature=.7, thinking_level='low') == 'complete'
    assert list(platform.stream_call([], model, temperature=.7, thinking_level='xhigh')) == ['streamed']
    assert recorder.calls == [
        {'model': model, 'messages': []},
        {'model': model, 'messages': [], 'reasoning_effort': 'low'},
        {'model': model, 'messages': [], 'stream': True, 'reasoning_effort': 'xhigh'},
    ]
    for rejected in ('none', 'max'):
        with pytest.raises(ModelCapabilityError):
            platform.make_call([], model, thinking_level=rejected)
        with pytest.raises(ModelCapabilityError):
            platform.stream_call([], model, thinking_level=rejected)
    assert len(recorder.calls) == 3


def test_gemini_4_neon_limits_levels_and_lists():
    assert get_front_models()[NEON] == 1_048_576
    capability = get_model_capability(NEON)
    metadata = capability['metadata']
    assert capability['provider'] == 'gemini'
    assert metadata['released'] == '2026-11-18'
    assert metadata['tier'] == 'paid_only'
    assert metadata['max_output_tokens'] == 1_048_576
    assert metadata['context_accounting'] == 'unified_input_thinking_output'
    assert metadata['per_request_output_tokens']['rest_nonstream'] == 65_536
    assert metadata['caching'] == 'implicit_only'
    assert NEON in GEMINI_MULTIMODAL_MODELS and NEON in GEMINI_THINKING_MODELS
    assert list_thinking_levels(NEON) == NEON_LEVELS
    assert default_thinking_level(NEON) == 'high'
    for rejected in ('minimal', 'none', 'max'):
        with pytest.raises(ModelCapabilityError):
            validate_thinking_level(NEON, rejected)


@pytest.mark.parametrize('stream', [False, True])
def test_gemini_4_neon_exact_payloads_and_ignored_parameter_omission(stream):
    for level in [None, *NEON_LEVELS]:
        platform, recorder = _gemini_platform()
        kwargs = dict(temperature=.8, top_p=.7, top_k=20, candidate_count=2,
                      thinking_budget=128, cached_content='unsupported',
                      max_output_tokens=262_144, thinking_level=level)
        result = (list(platform.stream_call([], NEON, **kwargs)) if stream
                  else platform.make_call([], NEON, **kwargs))
        assert result == (['streamed'] if stream else 'complete')
        config = {'max_output_tokens': 262_144}
        if level:
            config['thinking_config'] = {'thinking_level': level.upper()}
        assert _dump_gemini_call(recorder.calls[0]) == {
            'model': NEON, 'contents': [], 'config': config,
        }


@pytest.mark.parametrize('model', RETIRED_XAI)
def test_retired_grok_build_ids_route_locally_to_grok_4_7(model):
    assert model not in get_front_models()
    assert model in get_all_models()
    assert LATEST_MODELS_MAP[model] == 'grok-4.7'
    assert resolve_model_alias(model) == 'grok-4.7'
    assert get_all_models()[model] == 500_000
    metadata = MODEL_METADATA[model]
    assert metadata['release_stage'] == 'retired'
    assert metadata['local_substitute'] == 'grok-4.7'
    # Saved flows with no level keep the provider default; levels follow the substitute.
    assert validate_thinking_level(model, None) is None
    assert translate_thinking_level(model, None) == {}
    assert list_thinking_levels(model) == list_thinking_levels('grok-4.7')


def test_grok_build_eol_metadata_is_sourced():
    metadata = MODEL_METADATA['grok-build-0.1']
    assert metadata['retirement'] == '2026-11-19'
    assert metadata['replacement'] == 'grok-4.7'
    assert metadata['source'] == 'https://docs.x.ai/developers/release-notes'


def test_retired_grok_ids_never_reach_the_provider():
    platform, recorder = _grok_platform()
    for model in RETIRED_XAI:
        assert platform.make_call([], model) == 'complete'
        assert list(platform.stream_call([], model, thinking_level='high')) == ['streamed']
    sent = {call['model'] for call in recorder.calls}
    assert sent == {'grok-4.7'}
    assert recorder.calls[0] == {'model': 'grok-4.7', 'messages': []}
    assert recorder.calls[1]['reasoning_effort'] == 'high'


def test_selector_and_compatibility_rows():
    current = {row['model'] for row in serialize_model_catalog(frontend=True)['models']}
    assert {'gpt-6.2-astra', 'gpt-6.2-sol', NEON} <= current
    assert current.isdisjoint(RETIRED_XAI)
    rows = {row['model']: row for row in serialize_model_catalog(frontend=False)['models']}
    for model in RETIRED_XAI:
        assert rows[model]['resolved_model'] == 'grok-4.7'
        assert rows[model]['alias_for'] == 'grok-4.7'
    # grok-build-latest is an xAI alias for grok-4.5 and is unaffected.
    assert resolve_model_alias('grok-build-latest') == 'grok-4.5'
    # Sonnet and December 11 OpenAI retirements are confirmed.
    assert resolve_model_alias('claude-sonnet-4-5') == 'claude-sonnet-5-5'
    assert MODEL_METADATA['claude-sonnet-4-5']['retirement'] == '2026-11-30'
    for model in ('o3', 'gpt-5-mini', 'gpt-5-nano'):
        assert resolve_model_alias(model) == MODEL_METADATA[model]['local_substitute']
        assert MODEL_METADATA[model]['retirement'] == '2026-12-11'
