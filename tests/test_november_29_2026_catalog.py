"""Metadata-only release: keep existing selectors and invocation contracts."""
import pytest

from vectorvault.model_catalog import (
    ModelCapabilityError,
    get_model_capability,
    resolve_model_alias,
    serialize_model_catalog,
    translate_thinking_level,
)


# The SDK compatibility serializer omits the synthetic default row; the API adds it.
@pytest.mark.parametrize('frontend,count', [(True, 48), (False, 115)])
def test_opus_deprecation_is_advisory(frontend, count):
    opus = 'claude-opus-4-5'
    dated = 'claude-opus-4-5-20251101'
    rows = {row['model']: row for row in serialize_model_catalog(frontend)['models']}
    assert len(rows) == count
    row = rows[opus]
    assert row['resolved_model'] == opus
    assert row['alias_for'] is None
    assert row['token_limit'] == 200_000
    assert row['thinking_levels'] == ['low', 'medium', 'high']
    assert row['default_thinking_level'] == 'high'
    assert row['metadata']['max_output_tokens'] == 64_000
    assert row['metadata']['release_stage'] == 'deprecated'
    assert row['metadata']['deprecated'] == '2026-11-23'
    assert row['metadata']['retirement'] == '2027-01-22'
    assert row['metadata']['replacement'] == 'claude-opus-5-5'
    assert dated not in rows  # Provider notice covers this spelling; it's not a new catalog row.
    assert resolve_model_alias(dated, allow_unknown=True) == dated
    assert translate_thinking_level(dated, None) == {}
    assert translate_thinking_level(opus, None) == {}
    for level in row['thinking_levels']:
        assert translate_thinking_level(opus, level) == {'output_config': {'effort': level}}
    with pytest.raises(ModelCapabilityError):
        translate_thinking_level(opus, 'max')


def test_fable_retention_scope_does_not_change_adaptive_thinking():
    model = 'claude-fable-5-2'
    capability = get_model_capability(model)
    note = capability['metadata']['zero_data_retention_note']
    for phrase in ('30-day', 'Legacy ZDR', 'unless expressly authorized by Anthropic',
                   '(EFS) ZDR (beta)', 'Messages API', 'Anthropic-approved',
                   'explicitly configured EFS workspace', 'ancillary Claude Platform features',
                   'Do not assume VectorVault traffic is covered by EFS'):
        assert phrase in note
    assert capability['thinking']['levels'] == ['low', 'medium', 'high', 'xhigh', 'max']
    assert capability['thinking']['default'] == 'high'
    assert capability['thinking']['omit_parameters'] == ['temperature', 'top_p', 'top_k']
    assert translate_thinking_level(model, None) == {}
    assert translate_thinking_level(model, 'high') == {
        'output_config': {'effort': 'high'}, 'thinking': {'type': 'adaptive'},
    }


@pytest.mark.parametrize('model', ['chat-latest', 'chatgpt-latest'])
def test_chat_latest_documents_input_not_new_reasoning_or_routing(model):
    capability = get_model_capability(model)
    assert capability['resolved_model'] == 'chat-latest'
    assert capability['context_window'] == 400_000
    assert capability['metadata']['max_input_tokens'] == 272_000
    assert capability['metadata']['max_output_tokens'] == 128_000
    assert capability['metadata']['endpoints'] == ['chat_completions', 'responses']
    assert capability['thinking']['levels'] == []
    assert not capability['thinking']['supported']
    assert translate_thinking_level(model, None) == {}
    with pytest.raises(ModelCapabilityError):
        translate_thinking_level(model, 'low')
