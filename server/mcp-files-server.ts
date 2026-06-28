import { runOrchestrationServer } from "./mcp-orchestration.js";

try {
  await runOrchestrationServer("files-server");
} catch (error) {
  console.error(error);
  process.exitCode = 1;
}
