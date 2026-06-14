# Specification: Text file attachments in chat messages

## What changed

- Added support for attaching a single text file to a user message.
- The client now reads the selected file locally, stores the file text in message state, and sends it to the backend with the chat request.
- The UI shows a compact attachment chip with file name and size in the composer and in chat history, without rendering the file contents.
- The server validates and persists attachment metadata and text, then expands user messages with attachments into a single DeepSeek prompt string that includes file metadata and file contents.

## Files touched

- `server/index.ts`
- `src/App.tsx`
- `src/styles.css`
- `specifications/2026-06-14-file-attachments.md`

## Verification

- `npm run build` passed successfully (`tsc --noEmit` and `vite build` completed without errors).
- Coordinator smoke-tested backend validation on `PORT=3101` with empty `DEEPSEEK_API_KEY` for an empty request, unsupported extension, and a valid file-only payload reaching the API-key error.
