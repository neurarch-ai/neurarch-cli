/**
 * What the CLI gets in place of the web app's key store (see `build:hf-cli`). In the browser a Hugging Face
 * token lives in localStorage; in a terminal it is `HF_TOKEN`, which the loader reads before it asks here.
 */
export const useProviderStore = { getState: () => ({ getHFToken: (): string => '' }) };
