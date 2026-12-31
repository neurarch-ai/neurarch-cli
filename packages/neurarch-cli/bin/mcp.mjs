/**
 * `neurarch mcp`: the MCP server, started from the same command as everything else.
 *
 * bun.sh ships six tools as one binary with one version number; we ship the CLI and the MCP
 * server as two npm packages, so a person who has `npx neurarch` working still has to learn a
 * second package name to give their coding agent the same checks. This is the one-name entry:
 * it runs `npx -y neurarch-mcp` with stdio passed straight through (MCP speaks JSON-RPC over
 * stdin and stdout, so nothing may be printed here), and exits with the server's code.
 *
 *   claude mcp add neurarch -- npx -y neurarch mcp
 *
 * With no arguments it starts the server the way /mcp documents it, `--hosted --hf` (every tool,
 * Hugging Face ids allowed): `npx -y neurarch-mcp` alone prints its usage and exits 1, because the
 * bare server expects a model file. Any argument replaces that default entirely.
 *
 * It does not pin a server version: `npx -y neurarch-mcp` is what /mcp and the homepage give,
 * and a pin here would be a sixth place to bump on every MCP release.
 */
import { spawn as nodeSpawn } from 'node:child_process';

export const MCP_PACKAGE = 'neurarch-mcp';
/** What /mcp and llms.txt give for a coding agent with nothing mounted. */
export const DEFAULT_ARGS = ['--hosted', '--hf'];

const HELP = `neurarch mcp: start the Neurarch MCP server (the ${MCP_PACKAGE} package) on stdio.

  claude mcp add neurarch -- npx -y neurarch mcp

With no arguments it runs "npx -y ${MCP_PACKAGE} ${DEFAULT_ARGS.join(' ')}". Arguments after
"mcp" replace that default and go to the server as written, for example a
model file: neurarch mcp ./model.neurarch.json --watch
`;

/** The command line that starts the server, for the help and the test. */
export function mcpArgv(args) {
  return ['-y', MCP_PACKAGE, ...(args.length ? args : DEFAULT_ARGS)];
}

export function mcpCommand(args, { spawn = nodeSpawn, platform = process.platform } = {}) {
  if (args.length === 1 && (args[0] === '-h' || args[0] === '--help')) {
    // stderr: a client that launched us with --help by mistake must not read this as JSON-RPC.
    process.stderr.write(HELP);
    return Promise.resolve(0);
  }
  return new Promise((resolve) => {
    // npx is npx.cmd on Windows, which spawn only finds through a shell.
    const child = spawn('npx', mcpArgv(args), { stdio: 'inherit', shell: platform === 'win32' });
    const forward = (sig) => () => { try { child.kill(sig); } catch { /* already gone */ } };
    const onInt = forward('SIGINT');
    const onTerm = forward('SIGTERM');
    process.on('SIGINT', onInt);
    process.on('SIGTERM', onTerm);
    const done = (code) => { process.off('SIGINT', onInt); process.off('SIGTERM', onTerm); resolve(code); };
    child.on('error', (err) => {
      process.stderr.write(`neurarch mcp: could not start npx (${err.message}). Run "npx -y ${MCP_PACKAGE}" directly.\n`);
      done(1);
    });
    child.on('exit', (code, signal) => done(code ?? (signal ? 1 : 0)));
  });
}
