# 2026-06-18 User profile questionnaire

## Summary
Added a mandatory five-step user profile questionnaire, persisted the profile per `userId` on the server, injected the profile as hidden system context for every DeepSeek request, and exposed the saved profile in a right-side panel with edit support.

## Touched files
- `server/index.ts`
- `src/App.tsx`
- `src/styles.css`

## Verification
- `npm run build`
