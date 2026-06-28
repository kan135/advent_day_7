import OpenAI from "openai";

export const DEEPSEEK_BASE_URL = "https://api.deepseek.com";

export function createDeepSeekClient(apiKey: string) {
  return new OpenAI({
    apiKey,
    baseURL: DEEPSEEK_BASE_URL
  });
}
