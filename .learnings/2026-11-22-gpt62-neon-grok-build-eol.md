# November 22, 2026: GPT-6.2, Gemini 4 Neon, grok-build-0.1 end of life

GPT-6.2 Astra/Sol (Nov 17): the OpenAI model index lists `max` and the reasoning guide says only that `none` is rejected, but Chat Completions enumerates exactly low|medium|high|xhigh. Keep the wire-verified intersection, as with GPT-6/6.1. Responses reports `medium` as the effective default. Non-default temperature and any top_p return 400, so both go in OPENAI_NO_TEMPERATURE_LIST and `omit_parameters`.

Gemini 4 Neon (Nov 18) is Hydrogen-shaped: unified 1M window, 64K hop for both stream and REST non-stream, low|medium|high|xhigh, default high, rejects MINIMAL and candidateCount>1, ignores sampling. Copy the Hydrogen entry rather than Carbon/Argon. It is paid tier only.

xAI retirements are not always on a deprecations page. `grok-build-0.1` disappeared from GET /v1/models and started returning 404 the same week (xAI release notes, Nov 19). Always diff the provider model list against the catalog's current rows every week; a model that vanishes from the list while still `frontend: true` is a live breakage for anyone selecting it.

Provider calls resolve exactly one LATEST_MODELS_MAP hop (no chain). When retiring an alias target, repoint every alias that targeted it (here the grok-code-fast* IDs) directly at the new substitute, or they will send the dead ID upstream.

The xAI wire accepts `minimal` and `max` for grok-4.x and Gemini accepts `MAX` without error, but neither appears in first-party docs. That is lenient input handling, not a documented level; do not add undocumented levels to selectors. Universal probes are useful to catch real rejections (e.g. a level the catalog claims that now fails), not to widen sets.
