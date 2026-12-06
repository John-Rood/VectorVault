"""Provider lifecycle updates and the retired Sonnet compatibility routes."""
import pytest

from test_provider_thinking import _anthropic_platform
from vectorvault.ai import ANTHROPIC_NO_TEMPERATURE_LIST, MODEL_METADATA
from vectorvault.model_catalog import (
    get_model_capability,
    resolve_model_alias,
    serialize_model_catalog,
    translate_thinking_level,
)

SONNET_IDS = ('claude-sonnet-4-5', 'claude-sonnet-4-5-20250929')
TARGET = 'claude-sonnet-5-5'


@pytest.mark.parametrize('model', SONNET_IDS)
def test_sonnet_retirement_is_a_hidden_direct_alias(model):
    assert resolve_model_alias(model) == TARGET
    assert MODEL_METADATA[model]['local_substitute'] == TARGET
    assert MODEL_METADATA[model]['release_stage'] == 'retired'
    assert MODEL_METADATA[model]['retirement'] == '2026-11-30'
    assert model not in {r['model'] for r in serialize_model_catalog(frontend=True)['models']}
    rows = {r['model']: r for r in serialize_model_catalog(frontend=False)['models']}
    assert rows[model]['alias_for'] == rows[model]['resolved_model'] == TARGET
    assert rows[model]['token_limit'] == 200_000
    assert rows[model]['thinking_levels'] == ['low', 'medium', 'high', 'xhigh', 'max']


@pytest.mark.parametrize('model', SONNET_IDS)
@pytest.mark.parametrize('level', [None, 'medium'])
def test_sonnet_legacy_calls_preserve_omission_and_use_the_targets_sampling_contract(model, level):
    platform, recorder = _anthropic_platform()
    platform.no_temperature_list = ANTHROPIC_NO_TEMPERATURE_LIST
    assert platform.make_call([], model, temperature=.4, thinking_level=level) == 'complete'
    assert list(platform.stream_call([], model, temperature=.4, thinking_level=level)) == ['streamed']
    expected = {'model': TARGET, 'messages': [], 'max_tokens': 8192}
    if level is not None:
        expected.update(thinking={'type': 'adaptive'}, output_config={'effort': level})
    assert recorder.calls == [expected, {**expected, 'stream': True}]


def test_opus_fast_mode_notice_does_not_remove_effort_choices():
    opus = get_model_capability('claude-opus-4-8')
    assert opus['metadata']['fast_mode_supported'] is False
    assert opus['metadata']['fast_mode_removed'] == '2026-11-30'
    assert opus['thinking']['levels'] == ['low', 'medium', 'high', 'xhigh', 'max']


def test_argon_keeps_existing_settings_despite_deprecation():
    argon = get_model_capability('gemini-4-argon')
    assert argon['frontend'] and argon.get('alias_for') is None
    assert argon['metadata']['release_stage'] == 'deprecated'
    assert argon['metadata']['provider_redirect_date'] == '2026-12-15'
    assert argon['metadata']['replacement'] == 'gemini-4-carbon'
    assert argon['thinking']['levels'] == ['low', 'medium', 'high']
    assert translate_thinking_level('gemini-4-argon', 'medium') == {'thinking_config': {'thinking_level': 'MEDIUM'}}


@pytest.mark.parametrize('model', ['gemini-4-argon', 'gemini-4-carbon', 'gemini-4-neon', 'gemini-4-hydrogen'])
def test_gemini_4_durable_caching_does_not_enable_explicit_cache(model):
    caps = get_model_capability(model)
    metadata = caps['metadata']
    assert metadata['caching'] == 'implicit_only'
    assert '12 hours' in metadata['durable_implicit_caching_note']
    assert 'approved ZDR exception remain RAM-only' in metadata['durable_implicit_caching_note']
    assert 'cached_content' in metadata['unsupported_parameters']
    assert translate_thinking_level(model, None) == {}
    if model.endswith(('argon', 'carbon')):
        assert '$4 input, $0.20 cached input, and $20 output' in metadata['pricing_note']


def test_openai_pro_recommendation_is_not_a_chat_completions_alias():
    model = 'o3-pro'
    assert resolve_model_alias(model) == model
    assert MODEL_METADATA[model]['endpoints'] == ['responses']
    assert 'reasoning.mode: pro' in MODEL_METADATA[model]['replacement_note']
