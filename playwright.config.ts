import fs from "node:fs";
import { defineConfig } from "@playwright/test";

const localChrome = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const executablePath =
  process.env.PLAYWRIGHT_CHROME_PATH ||
  (fs.existsSync(localChrome) ? localChrome : undefined);

export default defineConfig({
  testDir: "web/app/e2e",
  timeout: 120_000,
  retries: 0,
  workers: 1,
  use: {
    headless: true,
    launchOptions: executablePath ? { executablePath } : undefined,
    viewport: { width: 1280, height: 800 },
  },
  reporter: "list",
});
