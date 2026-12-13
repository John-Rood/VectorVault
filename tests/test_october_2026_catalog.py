import pytest

from vectorvault.ai import ANTHROPIC_NO_TEMPERATURE_LIST, OPENAI_NO_TEMPERATURE_LIST, get_front_models
from vectorvault.model_catalog import (
    ModelCapabilityError, default_thinking_level, get_model_capability,
    list_thinking_levels, load_model_catalog, resolve_model_alias,
    translate_thinking_level, validate_thinking_level,
)


def test_october_stable_models_limits_and_current_selector_membership():
    current = get_front_models()
    for model, context, maximum_input in (
        ('gpt-6.1-sol', 1_050_000, 922_000),
        ('claude-sonnet-5-5', 1_000_000, 1_000_000),
    ):
        capability = get_model_capability(model)
        assert current[model] == context
        assert capability['metadata']['release_stage'] == 'stable'
        assert capability['metadata']['max_input_tokens'] == maximum_input
        assert capability['metadata']['max_output_tokens'] == 128_000
        assert resolve_model_alias(model) == model
        assert validate_thinking_level(model, None) is None
        assert translate_thinking_level(model, None) == {}
    assert 'gpt-6.1-sol' in OPENAI_NO_TEMPERATURE_LIST
    assert 'claude-sonnet-5-5' in ANTHROPIC_NO_TEMPERATURE_LIST


def test_gpt_61_sol_wire_verified_chat_completions_efforts():
    assert list_thinking_levels('gpt-6.1-sol') == ['low', 'medium', 'high', 'xhigh']
    assert default_thinking_level('gpt-6.1-sol') == 'medium'
    for level in list_thinking_levels('gpt-6.1-sol'):
        assert translate_thinking_level('gpt-6.1-sol', level) == {'reasoning_effort': level}
    for level in ('none', 'minimal', 'max'):
        with pytest.raises(ModelCapabilityError):
            validate_thinking_level('gpt-6.1-sol', level)
    assert 'Responses' in get_model_capability('gpt-6.1-sol')['metadata']['chat_completions_tool_note']


def test_sonnet_55_adaptive_efforts_and_separate_between_tools_mode():
    assert list_thinking_levels('claude-sonnet-5-5') == ['low', 'medium', 'high', 'xhigh', 'max']
    assert default_thinking_level('claude-sonnet-5-5') == 'high'
    for level in list_thinking_levels('claude-sonnet-5-5'):
        assert translate_thinking_level('claude-sonnet-5-5', level) == {
            'output_config': {'effort': level}, 'thinking': {'type': 'adaptive'},
        }
    for level in ('none', 'between_tools'):
        with pytest.raises(ModelCapabilityError):
            validate_thinking_level('claude-sonnet-5-5', level)


def test_october_release_preserves_prior_defaults_and_saved_model_aliases():
    assert load_model_catalog()['defaults'] == {
        'openai': 'gpt-6-astra', 'anthropic': 'claude-opus-5-5',
        'grok': 'grok-4.7', 'gemini': 'gemini-3.8-flash',
    }
    assert resolve_model_alias('claude-latest') == 'claude-opus-5-5'
    assert resolve_model_alias('grok-latest') == 'grok-4.3'
    assert list_thinking_levels('gpt-6-sol')[0] == 'none'
    assert resolve_model_alias('gemini-2.0-flash') == 'gemini-3.6-flash'


def test_legacy_sonnet_45_remains_backend_only_after_retirement():
    from vectorvault.ai import get_all_models
    assert 'claude-sonnet-4-5' not in get_front_models()
    assert 'claude-sonnet-4-5' in get_all_models()
    from vectorvault.ai import MODEL_METADATA
    metadata = MODEL_METADATA['claude-sonnet-4-5']
    assert metadata['release_stage'] == 'retired'
    assert metadata['deprecated'] == '2026-09-30'
    assert metadata['retirement'] == '2026-11-30'
    assert translate_thinking_level('claude-sonnet-4-5', None) == {}


@pytest.mark.parametrize('model,levels,default', [
    ('o3', ['low','medium','high','xhigh'], 'medium'),
    ('gpt-5-mini', ['minimal','low','medium','high'], 'medium'),
    ('gpt-5-nano', ['minimal','low','medium','high'], 'medium'),
    ('gpt-5.4', ['none','low','medium','high','xhigh'], 'none'),
    ('gpt-5.4-mini', ['none','low','medium','high','xhigh'], 'none'),
    ('gpt-5.4-nano', ['none','low','medium','high','xhigh'], 'none'),
])
def test_existing_stable_families_have_wire_verified_efforts(model, levels, default):
    assert list_thinking_levels(model) == levels
    assert default_thinking_level(model) == default
    assert translate_thinking_level(model, None) == {}
    from vectorvault.ai import get_all_models
    assert model in get_all_models()
    # GPT-5.4 Nano was deprecated by OpenAI on 2026-10-01 (shutdown 2027-04-01): backend/saved-flow only.
    # GPT-5.4 Nano (2026-10-01) and undated o3/GPT-5 Mini/Nano (shutdown 2026-12-11) are
    # deprecated: backend/saved-flow only.
    assert (model in get_front_models()) is (model not in {'gpt-5.4-nano', 'o3', 'gpt-5-mini', 'gpt-5-nano'})
    for level in levels:
        assert translate_thinking_level(model, level) == {'reasoning_effort': 'low' if level == 'minimal' else level}
    with pytest.raises(ModelCapabilityError):
        translate_thinking_level(model, 'max')


def test_responses_only_o3_pro_is_backend_only_not_a_chat_selector():
    from vectorvault.ai import get_all_models
    assert 'o3-pro' not in get_front_models()
    assert 'o3-pro' in get_all_models()
    assert get_model_capability('o3-pro')['metadata']['endpoints'] == ['responses']
    with pytest.raises(ModelCapabilityError, match='Responses API'):
        translate_thinking_level('o3-pro', None)


def test_gemini_31_flash_lite_native_levels_and_minimal_default():
    assert list_thinking_levels('gemini-3.1-flash-lite') == ['minimal','low','medium','high']
    assert default_thinking_level('gemini-3.1-flash-lite') == 'minimal'
    assert translate_thinking_level('gemini-3.1-flash-lite', None) == {}
    for level in list_thinking_levels('gemini-3.1-flash-lite'):
        assert translate_thinking_level('gemini-3.1-flash-lite', level) == {
            'thinking_config': {'thinking_level': level.upper()},
        }
    with pytest.raises(ModelCapabilityError):
        translate_thinking_level('gemini-3.1-flash-lite', 'none')


def test_account_restricted_gemini_25_flash_lite_is_backend_only():
    from vectorvault.ai import get_all_models, get_front_models
    assert 'gemini-2.5-flash-lite' not in get_front_models()
    assert 'gemini-2.5-flash-lite' in get_all_models()
    metadata = get_model_capability('gemini-2.5-flash-lite')['metadata']
    assert metadata['release_stage'] == 'restricted'
    assert 'gemini-3.5-flash-lite' in metadata['access_note']
    assert translate_thinking_level('gemini-2.5-flash-lite', None) == {}
