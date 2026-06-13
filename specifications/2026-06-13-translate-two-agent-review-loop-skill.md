# Translate two-agent review loop skill

## What changed

- Translated the `two-agent-review-loop` skill instructions from English to Russian.
- Localized the skill UI metadata while preserving the `$two-agent-review-loop` invocation name and technical model/tool identifiers.

## Files touched

- `/Users/artemkolganov/.codex/skills/two-agent-review-loop/SKILL.md`
- `/Users/artemkolganov/.codex/skills/two-agent-review-loop/agents/openai.yaml`
- `specifications/2026-06-13-translate-two-agent-review-loop-skill.md`

## Verification

- `python /Users/artemkolganov/.codex/skills/.system/skill-creator/scripts/quick_validate.py /Users/artemkolganov/.codex/skills/two-agent-review-loop` using a temporary venv with `PyYAML`: passed.
- `npm run build`: passed.
