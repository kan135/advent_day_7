import { runOrchestrationServer } from "./mcp-orchestration.js";

try {
  await runOrchestrationServer("news-server");
} catch (error) {
  console.error(error);
  process.exitCode = 1;
}
