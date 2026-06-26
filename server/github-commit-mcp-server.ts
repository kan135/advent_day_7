import { runGithubCommitMcpServer } from "./github-commit-mcp.js";

try {
  await runGithubCommitMcpServer();
} catch (error) {
  console.error(error);
  process.exitCode = 1;
}
