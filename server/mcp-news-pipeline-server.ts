import { runNewsPipelineMcpServer } from "./mcp-news-pipeline.js";

try {
  await runNewsPipelineMcpServer();
} catch (error) {
  console.error(error);
  process.exitCode = 1;
}
