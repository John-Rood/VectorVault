import types
import unittest

from vectorvault import ai


EXPECTED_CURRENT_MODEL_IDS = frozenset({'gpt-6.3-astra',
 'chat-latest',
 'claude-fable-5',
 'claude-fable-5-1',
 'claude-fable-5-2',
 'claude-haiku-4-5',
 'claude-latest',
 'claude-opus-4-5',
 'claude-opus-4-6',
 'claude-opus-4-7',
 'claude-opus-4-8',
 'claude-opus-5',
 'claude-opus-5-5',
 'claude-sonnet-4-6',
 'claude-sonnet-5',
 'claude-sonnet-5-5',
 'claude-haiku-5-5',
 'default',
 'gemini-3.1-flash-lite',
 'gemini-3.5-flash-lite',
 'gemini-3.6-flash',
 'gemini-3.8-flash',
 'gemini-4-argon',
 'gemini-4-carbon',
 'gemini-4-hydrogen',
 'gemini-4-neon',
 'gemini-latest',
 'gpt-5.4',
 'gpt-5.4-mini',
 'gpt-5.5',
 'gpt-5.6',
 'gpt-5.6-luna',
 'gpt-5.6-sol',
 'gpt-5.6-terra',
 'gpt-6-astra',
 'gpt-6.2-astra',
 'gpt-6.2-sol',
 'gpt-6.1-sol',
 'gpt-6.1-terra',
 'gpt-6-sol',
 'gpt-6-luna',
 'grok-4.20',
 'grok-4.20-0309-non-reasoning',
 'grok-4.20-0309-reasoning',
 'grok-4.3',
 'grok-4.5',
 'grok-4.6',
 'grok-4.7',
 'grok-latest'})
EXPECTED_COMPATIBILITY_MODEL_IDS = frozenset({'gpt-6.3-astra',
 'gpt-5-2025-08-07', 'gpt-5-mini-2025-08-07', 'gpt-5-nano-2025-08-07',
 'o3-2025-04-16', 'gpt-5-pro', 'gpt-5-pro-2025-10-06', 'o3-pro-2025-06-10',
 'chat-latest',
 'chatgpt-4o-latest',
 'chatgpt-latest',
 'claude-3-5-haiku-latest',
 'claude-3-5-sonnet-latest',
 'claude-3-7-sonnet-latest',
 'claude-fable-5',
 'claude-fable-5-1',
 'claude-fable-5-2',
 'claude-haiku-4-5',
 'claude-latest',
 'claude-opus-4-1',
 'claude-opus-4-5',
 'claude-opus-4-6',
 'claude-opus-4-7',
 'claude-opus-4-8',
 'claude-opus-5',
 'claude-opus-5-5',
 'claude-sonnet-4-0',
 'claude-sonnet-4-20250514',
 'claude-sonnet-4-5',
 'claude-sonnet-4-5-20250929',
 'claude-sonnet-4-6',
 'claude-sonnet-5',
 'claude-sonnet-5-5',
 'claude-haiku-5-5',
 'default',
 'gemini-2.0-flash',
 'gemini-2.5-flash',
 'gemini-2.5-flash-lite',
 'gemini-2.5-pro',
 'gemini-3-pro-image',
 'gemini-3-pro-image-preview',
 'gemini-3-pro-preview',
 'gemini-3.1-flash-lite',
 'gemini-3.1-pro',
 'gemini-3.1-pro-preview',
 'gemini-3.5-flash',
 'gemini-3.5-flash-lite',
 'gemini-3.6-flash',
 'gemini-3.7-flash',
 'gemini-3.8-flash',
 'gemini-4-argon',
 'gemini-4-carbon',
 'gemini-4-hydrogen',
 'gemini-4-neon',
 'gemini-latest',
 'gpt-3.5-turbo',
 'gpt-4',
 'gpt-4o',
 'gpt-4o-audio-preview',
 'gpt-4o-mini',
 'gpt-5',
 'gpt-5-chat-latest',
 'gpt-5-mini',
 'gpt-5-nano',
 'gpt-5.1',
 'gpt-5.1-chat-latest',
 'gpt-5.2',
 'gpt-5.2-chat-latest',
 'gpt-5.3',
 'gpt-5.3-chat-latest',
 'gpt-5.4',
 'gpt-5.4-chat-latest',
 'gpt-5.4-mini',
 'gpt-5.4-nano',
 'gpt-5.5',
 'gpt-5.5-chat-latest',
 'gpt-5.6',
 'gpt-5.6-luna',
 'gpt-5.6-sol',
 'gpt-5.6-terra',
 'gpt-6-astra',
 'gpt-6.2-astra',
 'gpt-6.2-sol',
 'gpt-6.1-sol',
 'gpt-6.1-terra',
 'gpt-6-sol',
 'gpt-6-luna',
 'grok-2-vision-latest',
 'grok-3',
 'grok-3-mini',
 'grok-4',
 'grok-4-1',
 'grok-4-1-fast-non-reasoning',
 'grok-4-1-fast-reasoning',
 'grok-4-2',
 'grok-4-3',
 'grok-4-fast-non-reasoning',
 'grok-4-fast-reasoning',
 'grok-4.20',
 'grok-4.20-0309',
 'grok-4.20-0309-non-reasoning',
 'grok-4.20-0309-reasoning',
 'grok-4.20-non-reasoning',
 'grok-4.20-non-reasoning-latest',
 'grok-4.20-reasoning',
 'grok-4.20-reasoning-latest',
 'grok-4.3',
 'grok-4.3-latest',
 'grok-4.5',
 'grok-4.5-latest',
 'grok-4.6',
 'grok-4.7',
 'grok-4.6-latest',
 'grok-build-0.1',
 'grok-build-latest',
 'grok-code-fast',
 'grok-code-fast-1',
 'grok-code-fast-1-0825',
 'grok-latest',
 'o1',
 'o1-mini',
 'o3',
 'o3-mini',
 'o3-pro',
 'o4-mini'})


class ModelCatalogTests(unittest.TestCase):
    def test_exact_catalogs(self):
        self.assertEqual(set(ai.get_front_models()), EXPECTED_CURRENT_MODEL_IDS)
        self.assertEqual(set(ai.get_all_models()), EXPECTED_COMPATIBILITY_MODEL_IDS)

    def test_august_2026_context_limits(self):
        for model in ('gpt-6-astra', 'gpt-5.6', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-5.6-luna'):
            self.assertEqual(ai.OPENAI_MODELS[model], 1_050_000)
            self.assertEqual(ai.MODEL_METADATA[model]['max_input_tokens'], 922_000)
            self.assertEqual(ai.MODEL_METADATA[model]['max_output_tokens'], 128_000)
        for model in ('claude-fable-5-1', 'claude-fable-5', 'claude-opus-5', 'claude-sonnet-5'):
            self.assertEqual(ai.ANTHROPIC_MODELS[model], 1_000_000)
        for model in (
            'claude-fable-5-1',
 'claude-fable-5-2', 'claude-fable-5', 'claude-opus-5', 'claude-sonnet-5',
            'claude-sonnet-5-5',
            'claude-opus-4-8', 'claude-opus-4-7', 'claude-opus-4-6',
            'claude-sonnet-4-6', 'claude-latest',
        ):
            self.assertEqual(ai.MODEL_METADATA[model]['max_output_tokens'], 128_000)
        for model in ('claude-opus-4-5', 'claude-sonnet-4-5', 'claude-haiku-4-5'):
            self.assertEqual(ai.MODEL_METADATA[model]['max_output_tokens'], 64_000)
            self.assertEqual(ai.ANTHROPIC_MODELS[model], 200_000)
        for model in ('grok-4.6', 'grok-4.6-latest', 'grok-4.5', 'grok-4.5-latest', 'grok-build-latest'):
            self.assertEqual(ai.GROK_MODELS[model], 500_000)
        for model in ('grok-4.3', 'grok-4.3-latest'):
            self.assertEqual(ai.GROK_MODELS[model], 1_000_000)
        for model in (
            'grok-4.20', 'grok-4.20-0309', 'grok-4.20-reasoning',
            'grok-4.20-reasoning-latest', 'grok-4.20-0309-reasoning',
            'grok-4.20-non-reasoning', 'grok-4.20-non-reasoning-latest',
            'grok-4.20-0309-non-reasoning',
        ):
            self.assertEqual(ai.GROK_MODELS[model], 1_000_000)
        # Retired 2026-11-19; resolved locally to grok-4.7 and inherit its window.
        for model in ('grok-build-0.1', 'grok-code-fast', 'grok-code-fast-1', 'grok-code-fast-1-0825'):
            self.assertEqual(ai.GROK_MODELS[model], 500_000)
        self.assertEqual(ai.GROK_MODELS['grok-latest'], 1_000_000)
        self.assertEqual(ai.OPENAI_MODELS['gpt-5.4'], 1_050_000)
        self.assertEqual(ai.OPENAI_MODELS['gpt-5.5'], 1_050_000)
        for model in ('gpt-5.4-mini', 'gpt-5.4-nano', 'chat-latest'):
            self.assertEqual(ai.OPENAI_MODELS[model], 400_000)
            self.assertEqual(ai.MODEL_METADATA[model]['max_output_tokens'], 128_000)
        self.assertEqual(ai.GEMINI_MODELS['gemini-3.8-flash'], 1_048_576)
        self.assertEqual(ai.MODEL_METADATA['gemini-3.8-flash']['max_output_tokens'], 65_536)
        self.assertEqual(ai.GEMINI_MODELS['gemini-3.7-flash'], 1_048_576)
        self.assertEqual(ai.MODEL_METADATA['gemini-3.7-flash']['max_output_tokens'], 65_536)
        self.assertEqual(ai.GEMINI_MODELS['gemini-3.6-flash'], 1_048_576)
        self.assertEqual(ai.GEMINI_MODELS['gemini-2.5-pro'], 1_048_576)
        self.assertEqual(ai.MODEL_METADATA['gemini-2.5-pro']['max_output_tokens'], 65_536)
        self.assertEqual(ai.GEMINI_MODELS['gemini-3.5-flash-lite'], 1_048_576)
        self.assertEqual(ai.GEMINI_MODELS['gemini-3.1-pro-preview'], 1_048_576)
        self.assertEqual(ai.GEMINI_MODELS['gemini-3-pro-image'], 131_072)
        self.assertEqual(ai.MODEL_METADATA['gemini-3-pro-image']['max_output_tokens'], 32_768)
        for model in ('claude-opus-4-8', 'claude-opus-4-7', 'claude-opus-4-6'):
            self.assertEqual(ai.ANTHROPIC_MODELS[model], 1_000_000)
        # Retired OpenAI IDs inherit their local substitute's context window.
        self.assertEqual(ai.OPENAI_MODELS['gpt-4'], 1_050_000)
        self.assertEqual(ai.OPENAI_MODELS['gpt-3.5-turbo'], 1_050_000)
        self.assertEqual(ai.OPENAI_MODELS['gpt-5.3-chat-latest'], 1_050_000)

    def test_latest_and_default_routes(self):
        expected = {
            'chatgpt-latest': 'chat-latest',
            'gpt-5.3': 'gpt-5.4',
            'gpt-5.4-chat-latest': 'gpt-5.4',
            'gpt-5.5-chat-latest': 'gpt-5.5',
            'claude-latest': 'claude-opus-5-5',
            'grok-latest': 'grok-4.3',
            'grok-4.3-latest': 'grok-4.3',
            'grok-4.5-latest': 'grok-4.5',
            'grok-4.6-latest': 'grok-4.6',
            'grok-build-latest': 'grok-4.5',
            'grok-4.20': 'grok-4.20-0309-reasoning',
            'grok-4.20-0309': 'grok-4.20-0309-reasoning',
            'grok-4.20-reasoning': 'grok-4.20-0309-reasoning',
            'grok-4.20-reasoning-latest': 'grok-4.20-0309-reasoning',
            'grok-4.20-non-reasoning': 'grok-4.20-0309-non-reasoning',
            'grok-4.20-non-reasoning-latest': 'grok-4.20-0309-non-reasoning',
            'grok-4-3': 'grok-4.3',
            'grok-code-fast': 'grok-4.7',
            'grok-code-fast-1': 'grok-4.7',
            'grok-code-fast-1-0825': 'grok-4.7',
            'grok-build-0.1': 'grok-4.7',
            'grok-3': 'grok-4.3',
            'gemini-latest': 'gemini-3.8-flash',
            'gemini-3.1-pro': 'gemini-3.1-pro-preview',
            'gemini-3-pro-preview': 'gemini-3.1-pro-preview',
            'gemini-3-pro-image-preview': 'gemini-3-pro-image',
            'gemini-2.0-flash': 'gemini-3.6-flash',
            # OpenAI shut these down; resolve to provider-documented substitutes.
            'o4-mini': 'gpt-5.6-terra',
            'o1': 'gpt-5.6-sol',
            'o1-mini': 'gpt-5.6-terra',
            'o3-mini': 'gpt-5.6-sol',
            'gpt-4': 'gpt-5.6-sol',
            'gpt-3.5-turbo': 'gpt-5.6-terra',
            'chatgpt-4o-latest': 'gpt-5.6-sol',
            'gpt-5-chat-latest': 'gpt-5.6-sol',
            'gpt-5.1-chat-latest': 'gpt-5.6-sol',
            'gpt-5.2-chat-latest': 'gpt-5.6-sol',
            'gpt-5.3-chat-latest': 'gpt-5.6-sol',
        }
        for alias, target in expected.items():
            self.assertEqual(ai.LATEST_MODELS_MAP[alias], target)
        self.assertNotIn('gpt-4o-audio-preview', ai.LATEST_MODELS_MAP)
        self.assertEqual(ai.MODEL_METADATA['gpt-5.3-chat-latest']['release_stage'], 'retired')
        self.assertEqual(ai.OPENAI_MODELS['default'], 'gpt-6-astra')
        self.assertEqual(ai.ANTHROPIC_MODELS['default'], 'claude-opus-5-5')
        self.assertEqual(ai.GROK_MODELS['default'], 'grok-4.7')
        self.assertEqual(ai.GEMINI_MODELS['default'], 'gemini-3.8-flash')

    def test_compatibility_aliases_are_resolved_before_openai_call(self):
        captured = []

        def create(**kwargs):
            captured.append(kwargs['model'])
            message = types.SimpleNamespace(content='ok')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

        platform = ai.OpenAIPlatform.__new__(ai.OpenAIPlatform)
        platform.client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
        )
        platform.no_temperature_list = []
        for alias, upstream in (
            ('chatgpt-latest', 'chat-latest'),
            ('gpt-5.3', 'gpt-5.4'),
            ('gpt-5.4-chat-latest', 'gpt-5.4'),
            ('gpt-5.5-chat-latest', 'gpt-5.5'),
        ):
            self.assertEqual(platform.make_call([], alias, timeout=1), 'ok')
            self.assertEqual(captured[-1], upstream)
        self.assertNotIn('chatgpt-latest', captured)

    def test_xai_aliases_are_resolved_before_provider_call(self):
        captured = []

        def create(**kwargs):
            captured.append(kwargs['model'])
            message = types.SimpleNamespace(content='ok')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

        platform = ai.GrokPlatform.__new__(ai.GrokPlatform)
        platform.client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
        )
        for alias, upstream in (
            ('grok-4.6-latest', 'grok-4.6'),
            ('grok-4.5-latest', 'grok-4.5'),
            ('grok-build-latest', 'grok-4.5'),
            ('grok-code-fast', 'grok-4.7'),
            ('grok-build-0.1', 'grok-4.7'),
            ('grok-4.20', 'grok-4.20-0309-reasoning'),
            ('grok-4.20-non-reasoning-latest', 'grok-4.20-0309-non-reasoning'),
        ):
            self.assertEqual(platform.make_call([], alias, timeout=1), 'ok')
            self.assertEqual(captured[-1], upstream)
        self.assertNotIn('grok-build-latest', captured)

    def test_front_catalog_hides_legacy_but_backend_retains_it(self):
        backend = ai.get_all_models()
        frontend = ai.get_front_models()
        for legacy in ('gpt-5.3', 'gpt-5.4-chat-latest', 'chatgpt-latest', 'claude-sonnet-4-0', 'claude-sonnet-4-20250514', 'grok-3', 'grok-4', 'grok-4-3', 'gemini-3.1-pro'):
            self.assertIn(legacy, backend)
            self.assertNotIn(legacy, frontend)
        for provider_alias in (
            'grok-4.3-latest', 'grok-4.5-latest', 'grok-4.6-latest', 'grok-build-latest',
            'grok-4.20-0309', 'grok-4.20-reasoning',
            'grok-4.20-reasoning-latest', 'grok-4.20-non-reasoning',
            'grok-4.20-non-reasoning-latest', 'grok-code-fast-1',
            'grok-code-fast-1-0825',
        ):
            self.assertIn(provider_alias, backend)
            self.assertNotIn(provider_alias, frontend)
        self.assertNotIn('claude-mythos-5', backend)
        self.assertNotIn('gemini-3-pro-preview', frontend)
        self.assertIn('gemini-3.1-pro-preview', backend)
        self.assertNotIn('gemini-3.1-pro-preview', frontend)

    def test_current_multimodal_and_sampling_capabilities(self):
        for model in ('gpt-6-astra', 'gpt-5.6', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-5.6-luna'):
            self.assertIn(model, ai.OPENAI_IMG_CAPABLE)
        for model in ('claude-fable-5-1', 'claude-fable-5', 'claude-opus-5', 'claude-sonnet-5'):
            self.assertIn(model, ai.ANTHROPIC_NO_TEMPERATURE_LIST)
        for model in ('claude-fable-5-1', 'claude-fable-5', 'claude-opus-5', 'claude-sonnet-5',
                      'claude-sonnet-5-5', 'claude-opus-4-8', 'claude-latest'):
            self.assertIn('browser_use', ai.MODEL_METADATA[model]['tools'])
            self.assertIn('computer_use', ai.MODEL_METADATA[model]['tools'])
        self.assertNotIn('browser_use', ai.MODEL_METADATA['claude-opus-4-7'].get('tools', []))
        for model in ('gemini-3.7-flash', 'gemini-3.6-flash', 'gemini-3.5-flash-lite'):
            self.assertIn(model, ai.GEMINI_MULTIMODAL_MODELS)
            self.assertIn(model, ai.GEMINI_THINKING_MODELS)


if __name__ == '__main__':
    unittest.main()
