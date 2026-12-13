"""December 13 OpenAI Chat Completions and saved-ID migration contracts."""
import pytest

from test_provider_thinking import _openai_platform
from test_thinking_propagation import _bare_vault
from vectorvault.ai import LLMClient, LATEST_MODELS_MAP, MODEL_METADATA, OPENAI_IMG_CAPABLE, OPENAI_MODELS, OPENAI_NO_TEMPERATURE_LIST
from vectorvault.model_catalog import (
    ModelCapabilityError, enrich_model_metadata, get_model_capability,
    list_thinking_levels, load_model_catalog, resolve_model_alias,
    serialize_model_catalog, translate_thinking_level, validate_thinking_level,
)

ASTRA = 'gpt-6.3-astra'
ALIASES = {
    'gpt-5': 'gpt-6.2-sol', 'gpt-5-2025-08-07': 'gpt-6.2-sol',
    'o3': 'gpt-6.2-sol', 'o3-2025-04-16': 'gpt-6.2-sol',
    'gpt-5-mini': 'gpt-6.1-terra', 'gpt-5-mini-2025-08-07': 'gpt-6.1-terra',
    'gpt-5-nano': 'gpt-6-luna', 'gpt-5-nano-2025-08-07': 'gpt-6-luna',
}
PRO_IDS = ('o3-pro', 'o3-pro-2025-06-10', 'gpt-5-pro', 'gpt-5-pro-2025-10-06')


def test_astra_is_current_with_exact_chat_capabilities_and_standard_rates():
    picker = {row['model']: row for row in serialize_model_catalog()['models']}
    assert len(picker) == 49
    assert not picker.keys() & (ALIASES.keys() | set(PRO_IDS))
    assert load_model_catalog()['defaults'] == {
        'openai': 'gpt-6-astra', 'anthropic': 'claude-opus-5-5',
        'gemini': 'gemini-3.8-flash', 'grok': 'grok-4.7',
    }
    assert picker['default']['resolved_model'] == 'gpt-6-astra'
    caps = get_model_capability(ASTRA)
    metadata = caps['metadata']
    assert caps['context_window'] == picker[ASTRA]['token_limit'] == 1_050_000
    assert metadata['max_input_tokens'] == 922_000
    assert metadata['max_output_tokens'] == 128_000
    assert metadata['modalities'] == {'input': ['text', 'image'], 'output': ['text']}
    assert metadata['endpoints'] == ['chat_completions']
    assert not metadata.get('tools')
    assert {'temperature', 'top_p', 'tools'} <= set(metadata['unsupported_parameters'])
    assert metadata['pricing_usd_per_million_text_tokens'] == {
        'standard': {'input': 8, 'cached_input': .4, 'output': 40, 'cache_write_30m': 10, 'cache_write_12h': 20},
        'long_context': {'applies_above_input_tokens': 272_000, 'input': 16, 'cached_input': .8, 'output': 60, 'cache_write_30m': 20, 'cache_write_12h': 40},
    }
    assert ASTRA in OPENAI_IMG_CAPABLE
    assert ASTRA in OPENAI_NO_TEMPERATURE_LIST
    assert picker[ASTRA]['thinking_levels'] == ['low', 'medium', 'high', 'xhigh']
    assert picker[ASTRA]['default_thinking_level'] == 'medium'


@pytest.mark.parametrize('level', [None, 'low', 'medium', 'high', 'xhigh'])
def test_astra_chat_and_stream_omit_unsupported_parameters(level):
    platform, recorder = _openai_platform()
    platform.no_temperature_list = OPENAI_NO_TEMPERATURE_LIST
    request = dict(model=ASTRA, temperature=.2, thinking_level=level, top_p=.5, tools=[{'type': 'function'}])
    assert platform.make_call([], **request) == 'complete'
    assert list(platform.stream_call([], **request)) == ['streamed']
    expected = {'model': ASTRA, 'messages': []}
    if level is not None:
        expected['reasoning_effort'] = level
    assert recorder.calls == [expected, {**expected, 'stream': True}]


@pytest.mark.parametrize('level', ['none', 'minimal', 'max'])
def test_astra_rejects_non_chat_effort_before_calling_sdk(level):
    platform, recorder = _openai_platform()
    with pytest.raises(ModelCapabilityError):
        platform.make_call([], ASTRA, thinking_level=level)
    with pytest.raises(ModelCapabilityError):
        platform.stream_call([], ASTRA, thinking_level=level)
    assert not recorder.calls


@pytest.mark.parametrize('old,target', ALIASES.items())
def test_dec_11_chat_aliases_keep_saved_settings_in_api_and_sdk(old, target):
    details = MODEL_METADATA[old]
    assert details['local_substitute'] == LATEST_MODELS_MAP[old] == resolve_model_alias(old) == target
    assert details['release_stage'] == 'retired'
    assert details['retirement'] == '2026-12-11'
    assert details['max_input_tokens'] == 922_000
    legacy = next(row for row in serialize_model_catalog(frontend=False)['models'] if row['model'] == old)
    assert legacy['alias_for'] == target
    assert legacy['metadata']['release_stage'] == 'retired'
    allowed = list_thinking_levels(old)
    assert legacy['thinking_levels'] == enrich_model_metadata([{'model': old}])[0]['thinking']['levels'] == allowed
    platform, recorder = _openai_platform()
    platform.no_temperature_list = OPENAI_NO_TEMPERATURE_LIST
    for level in [None, *allowed]:
        expected = {'model': target, 'messages': []}
        if level is not None:
            normalized = 'low' if level == 'minimal' else level
            expected['reasoning_effort'] = normalized
            assert validate_thinking_level(old, level) == normalized
        else:
            assert validate_thinking_level(old, None) is None
        assert platform.make_call([], old, temperature=.4, thinking_level=level) == 'complete'
        assert list(platform.stream_call([], old, temperature=.4, thinking_level=level)) == ['streamed']
        assert recorder.calls[-2:] == [expected, {**expected, 'stream': True}]
    assert ('minimal' in allowed) == old.startswith(('gpt-5-mini', 'gpt-5-nano'))
    with pytest.raises(ModelCapabilityError):
        translate_thinking_level(target, 'minimal')


def test_legacy_minimal_is_preserved_through_llm_and_vault_pre_resolution(monkeypatch):
    platform, recorder = _openai_platform()
    platform.default_model = 'gpt-6-astra'
    platform.model_token_limits = OPENAI_MODELS
    monkeypatch.setattr(platform, 'get_tokens', lambda _: 10)
    client = LLMClient(platform)
    old = 'gpt-5-mini-2025-08-07'
    assert client.text_llm('Hello', model=old, thinking_level='minimal') == 'complete'
    assert list(client.llm_stream_internal('Hello', model=old, thinking_level='minimal')) == ['streamed']
    assert [call['model'] for call in recorder.calls] == ['gpt-6.1-terra'] * 2
    assert [call['reasoning_effort'] for call in recorder.calls] == ['low'] * 2
    vault = _bare_vault()
    assert vault.get_chat('Hello', model=old, thinking_level='minimal') == 'complete'
    assert vault.loaded_models == ['gpt-6.1-terra']
    assert vault._ai.calls == [('llm', 'low')]


@pytest.mark.parametrize('model', PRO_IDS)
def test_retired_pro_is_a_non_routable_compatibility_row(model):
    assert model not in LATEST_MODELS_MAP
    assert resolve_model_alias(model) == model
    metadata = MODEL_METADATA[model]
    assert metadata['release_stage'] == 'retired'
    assert metadata['endpoints'] == ['responses']
    assert 'reasoning.mode: pro' in metadata['replacement_note']
    platform, recorder = _openai_platform()
    with pytest.raises(ModelCapabilityError, match='Responses-only model retired'):
        validate_thinking_level(model, None)
    with pytest.raises(ModelCapabilityError, match='Responses API'):
        platform.make_call([], model)
    with pytest.raises(ModelCapabilityError, match='Responses API'):
        platform.stream_call([], model)
    with pytest.raises(ModelCapabilityError, match='Responses API'):
        platform.model_check(1_000_000, model)
    assert recorder.calls == []
