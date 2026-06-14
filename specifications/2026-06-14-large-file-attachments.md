# Specification: Large text file attachment passthrough

## What changed

- Removed the 512 KiB application-level attachment size limit from the client and server.
- Kept extension and non-empty text validation so selected files are still treated as text attachments.
- Increased the default JSON request body limit to `25mb` and made it configurable with `REQUEST_BODY_LIMIT`.
- The server now stores the actual UTF-8 byte size of attachment text without rejecting large files before the DeepSeek API call.

## Files touched

- `server/index.ts`
- `src/App.tsx`
- `specifications/2026-06-14-file-attachments.md`
- `specifications/2026-06-14-large-file-attachments.md`

## Verification

- `npm run build` passed successfully (`tsc --noEmit` and `vite build` completed without errors).
- Backend smoke-tested a 4.7 MiB text attachment payload with empty `DEEPSEEK_API_KEY`; the request passed local attachment validation and reached the API-key configuration guard.
