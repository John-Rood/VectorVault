# Lifecycle metadata and saved-flow compatibility — 2026-11-29

## What happened

Anthropic announced Claude Opus 4.5 retirement. Replaying a saved node with explicit `medium` effort against the live Flow Builder code and a catalog with that row removed cleared the saved effort when restoring the editor, even though the legacy model ID remained visible.

## Root cause

The client restores the model and thinking controls from the current picker payload. The legacy model label alone cannot supply the missing thinking options. The SDK compatibility serializer also omits the synthetic `default` row: compare 48/115 SDK rows with 48/116 API rows rather than assuming identical counts for those distinct layers.

## Fix and prevention

Publish the deprecation as advisory metadata without hiding or rerouting Opus 4.5. Before any future removal, verify that saved settings survive load/save/export on the actual deployed client against both catalog versions, including still-cached client builds. Do not confuse a provider's recommended replacement with a runtime alias change. Likewise, Anthropic's EFS ZDR beta is an explicitly configured, eligible Messages API workspace arrangement; never infer coverage from a model's availability.
