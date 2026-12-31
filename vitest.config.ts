import { defineConfig } from 'vitest/config';
import { fileURLToPath } from 'node:url';

const at = (p: string) => fileURLToPath(new URL(p, import.meta.url));

export default defineConfig({
  resolve: {
    alias: [
      { find: '@/utils/telemetry', replacement: at('./scripts/cliStubs/telemetry.ts') },
      { find: '@/utils/toastStore', replacement: at('./scripts/cliStubs/toastStore.ts') },
      { find: '@/utils/providerStore', replacement: at('./scripts/cliStubs/providerStore.ts') },
      { find: /^@\//, replacement: at('./src') + '/' },
      { find: '@neurarch/graph-core', replacement: at('./packages/graph-core/src/index.ts') },
    ],
  },
  test: { include: ['src/**/*.test.ts', 'scripts/**/*.test.ts', 'lib/**/*.test.ts'] },
});
