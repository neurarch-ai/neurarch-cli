import { describe, expect, it } from 'vitest';
import { assessRef, attnRepoRefs, fileClass, filesDiffer, fixPythonCall, fixShellLine, scanBom, codeChanged, recordedSince, remoteCodeOf, codeMapFilesToRead, withCodeMaps, scanExitCode, weightFormat, type HubInfo, type RecordedChange } from './modelScan';
import { scanModelRefs, scanPins } from './pinCheck';

const SHA_A = 'a'.repeat(40);
const SHA_B = 'b'.repeat(40);
const sib = (rfilename: string, blobId = 'x') => ({ rfilename, blobId });
const info = (sha: string, siblings: ReturnType<typeof sib>[], auto_map?: Record<string, unknown>): HubInfo => ({ sha, lastModified: sha === SHA_A ? '2025-01-01T00:00:00.000Z' : '2026-01-01T00:00:00.000Z', siblings, config: auto_map ? { auto_map } : {} });
const kinds = (fs: { kind: string }[]) => fs.map((f) => f.kind);

describe('scanModelRefs', () => {
  const py = `from transformers import AutoModel\nAutoModel.from_pretrained("org/a")\nAutoModel.from_pretrained("org/b", revision="${SHA_A}")\nAutoModel.from_pretrained("org/c", revision="${SHA_A}", code_revision="${SHA_B}")\n`;
  it('keeps pinned downloads that pin-check drops, and records code_revision', () => {
    expect(scanPins('m.py', py).map((h) => h.repo)).toEqual(['org/a']);
    const refs = scanModelRefs('m.py', py);
    expect(refs.map((h) => [h.repo, !!h.pinned, !!h.codeRevision])).toEqual([['org/a', false, false], ['org/b', true, false], ['org/c', true, true]]);
    expect(refs[1].revision).toBe(SHA_A);
  });
  it('does not leak pinned hits into a later pin-check call', () => {
    scanModelRefs('m.py', py);
    expect(scanPins('m.py', py)).toHaveLength(1);
  });
  it('reads SentenceTransformer, and code_revision passed inside model_kwargs', () => {
    const st = `from sentence_transformers import SentenceTransformer\nm = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", revision="${SHA_A}", trust_remote_code=True)\nn = SentenceTransformer("org/e", revision="${SHA_A}", trust_remote_code=True, model_kwargs={"code_revision": "${SHA_B}"})\n`;
    expect(scanModelRefs('e.py', st).map((h) => [h.repo, !!h.pinned, !!h.codeRevision])).toEqual([['nomic-ai/nomic-embed-text-v1.5', true, false], ['org/e', true, true]]);
    expect(scanPins('e.py', `from sentence_transformers import SentenceTransformer\nSentenceTransformer("org/f")\n`).map((h) => h.rule)).toEqual(['pin/hf-unpinned']);
  });
  it('resolves a repo id and a commit held in module constants, and never for pin-check', () => {
    const v = `from transformers import AutoModel\nMODEL_ID = "nomic-ai/nomic-embed-text-v1.5"\nREV = "${SHA_A}"\nm = AutoModel.from_pretrained(MODEL_ID, revision=REV, trust_remote_code=True)\n`;
    expect(scanModelRefs('v.py', v)).toEqual([expect.objectContaining({ repo: 'nomic-ai/nomic-embed-text-v1.5', revision: SHA_A, pinned: true, via: 'variable' })]);
    expect(scanPins('v.py', v)).toEqual([]);
    // a name given two values is not resolved
    const two = `from transformers import AutoModel\nM = "org/a"\nM = "org/b"\nAutoModel.from_pretrained(M)\n`;
    expect(scanModelRefs('t.py', two)).toEqual([]);
    // a keyword argument is not an assignment
    const kwarg = `from transformers import AutoModel\nf(M="org/a")\nAutoModel.from_pretrained(M)\n`;
    expect(scanModelRefs('k.py', kwarg)).toEqual([]);
  });
  it('reads an id that reaches the load as a default value, and labels it so', () => {
    // a parameter default (the shape of Not-Diamond/RoRF rorf/router/embeddings.py)
    const param = `from transformers import AutoModel\nclass E:\n    def __init__(self, model_name: str = "jinaai/jina-embeddings-v3"):\n        self.m = AutoModel.from_pretrained(\n            model_name,\n            trust_remote_code=True,\n        )\n`;
    expect(scanModelRefs('p.py', param)).toEqual([expect.objectContaining({ repo: 'jinaai/jina-embeddings-v3', via: 'default', line: 4, rule: 'pin/hf-unpinned' })]);
    // the default belongs to its own function: the same name in another function is not resolved
    const scoped = `from transformers import AutoModel\ndef a(name="org/a"):\n    return 1\ndef b(name):\n    return AutoModel.from_pretrained(name)\n`;
    expect(scanModelRefs('s.py', scoped)).toEqual([]);
    // an argparse default (the shape of skypilot examples/redisvl-vector-search/compute_embeddings.py)
    const argp = `import argparse\nfrom sentence_transformers import SentenceTransformer\nparser = argparse.ArgumentParser()\nparser.add_argument('--model-name', type=str,\n                    default='nomic-ai/nomic-embed-text-v2-moe')\nargs = parser.parse_args()\nmodel = SentenceTransformer(args.model_name, trust_remote_code=True)\n`;
    expect(scanModelRefs('a.py', argp)).toEqual([expect.objectContaining({ repo: 'nomic-ai/nomic-embed-text-v2-moe', via: 'default', line: 7 })]);
    // an instance attribute set from a literal, and one set from a parameter default
    const attr = `from transformers import AutoModel\nclass A:\n    def __init__(self, repo="org/b"):\n        self.name = 'Alibaba-NLP/gte-multilingual-base'\n        self.repo = repo\n    def load(self):\n        AutoModel.from_pretrained(self.name, trust_remote_code=True)\n        AutoModel.from_pretrained(self.repo)\n`;
    expect(scanModelRefs('t.py', attr).map((h) => [h.repo, h.via])).toEqual([['Alibaba-NLP/gte-multilingual-base', 'variable'], ['org/b', 'default']]);
    // an env fallback, at the call and through a constant; and "x or literal"
    const env = `import os\nfrom transformers import AutoModel\nMODEL = os.getenv("EMBED_MODEL", "org/c")\nAutoModel.from_pretrained(MODEL)\nAutoModel.from_pretrained(os.environ.get("M", "org/d"))\ndef f(name=None):\n    return AutoModel.from_pretrained(name or "org/e")\n`;
    expect(scanModelRefs('e.py', env).map((h) => [h.repo, h.via])).toEqual([['org/c', 'default'], ['org/d', 'default'], ['org/e', 'default']]);
    // pin-check keeps Bandit's rule: a name is not judged as the literal behind it
    for (const src of [param, argp, attr, env]) expect(scanPins('x.py', src).every((h) => h.repo === undefined)).toBe(true);
  });
  it('reads LangChain and LlamaIndex embedding classes, with the pin LangChain keeps in model_kwargs', () => {
    const lc = `from langchain_huggingface import HuggingFaceEmbeddings\na = HuggingFaceEmbeddings(model_name="nomic-ai/nomic-embed-text-v1", model_kwargs={"trust_remote_code": True, "revision": "${SHA_A}"})\nb = HuggingFaceEmbeddings(model_name="org/b", model_kwargs={"trust_remote_code": True})\n`;
    expect(scanModelRefs('l.py', lc).map((h) => [h.repo, !!h.pinned, h.wrapper])).toEqual([['nomic-ai/nomic-embed-text-v1', true, true], ['org/b', false, true]]);
    const li = `from llama_index.embeddings.huggingface import HuggingFaceEmbedding\nm = HuggingFaceEmbedding(model_name="nomic-ai/nomic-embed-text-v2-moe", trust_remote_code=True)\n`;
    expect(scanModelRefs('i.py', li)).toEqual([expect.objectContaining({ repo: 'nomic-ai/nomic-embed-text-v2-moe', wrapper: true, api: 'HuggingFaceEmbedding' })]);
    // a model_kwargs dict built elsewhere, in a file that mentions a revision key: the pin cannot be read, so nothing is claimed
    const hidden = `from langchain_huggingface import HuggingFaceEmbeddings\nkw = dict(base)\nkw["revision"] = REV\ne = HuggingFaceEmbeddings(model_name="org/c", model_kwargs=kw)\n`;
    expect(scanModelRefs('h.py', hidden)).toEqual([]);
    // a class of the same name from somewhere else is not read, and pin-check never reads these
    expect(scanModelRefs('o.py', `from mylib import HuggingFaceEmbeddings\nHuggingFaceEmbeddings(model_name="org/d")\n`)).toEqual([]);
    expect(scanPins('l.py', lc)).toEqual([]);
  });
  it('records whether a Python load passes trust_remote_code, and stays silent where the file does not say', () => {
    const src = `from transformers import AutoModel, AutoTokenizer\nfrom huggingface_hub import snapshot_download\nAutoTokenizer.from_pretrained("Alibaba-NLP/gte-large-en-v1.5", cache_dir="/tmp")\nAutoModel.from_pretrained("org/a", trust_remote_code=True)\nAutoModel.from_pretrained("org/b", trust_remote_code=False)\nAutoModel.from_pretrained("org/c", trust_remote_code=flag)\nsnapshot_download(repo_id="org/d")\n`;
    expect(scanModelRefs('t.py', src).map((h) => [h.repo, h.trustRemoteCode])).toEqual([['Alibaba-NLP/gte-large-en-v1.5', false], ['org/a', true], ['org/b', false], ['org/c', true], ['org/d', undefined]]);
    const lc = `from langchain_huggingface import HuggingFaceEmbeddings\nHuggingFaceEmbeddings(model_name="org/a", model_kwargs={"trust_remote_code": True})\nHuggingFaceEmbeddings(model_name="org/b")\nHuggingFaceEmbeddings(model_name="org/c", model_kwargs=kw)\n`;
    expect(scanModelRefs('l.py', lc).map((h) => [h.repo, h.trustRemoteCode])).toEqual([['org/a', true], ['org/b', false], ['org/c', undefined]]);
    expect(scanModelRefs('m.py', `from mteb.model_meta import ModelMeta\nModelMeta(name="org/x", revision="${SHA_A}")\n`)[0].trustRemoteCode).toBeUndefined();
  });
  it('reads a metadata record (MTEB ModelMeta) with a Hub id and a commit, without any HF import', () => {
    const mteb = `from mteb.model_meta import ModelMeta\nnomic = ModelMeta(\n    loader=None,\n    name="nomic-ai/nomic-embed-text-v1.5",\n    revision="b0753ae76394dd36bcfb912a46018088bca48be0",\n)\nother = ModelMeta(name="org/x", revision="main")\n`;
    expect(scanModelRefs('mteb/models/nomic.py', mteb)).toEqual([expect.objectContaining({ repo: 'nomic-ai/nomic-embed-text-v1.5', pinned: true, via: 'record', line: 2 })]);
    expect(scanPins('mteb/models/nomic.py', mteb)).toEqual([]);
  });
  it('reads serving env vars in a Kubernetes manifest, a compose file and a Dockerfile', () => {
    const k8s = `spec:\n  containers:\n    - image: ghcr.io/huggingface/text-embeddings-inference:1.5\n      env:\n        - name: MODEL_ID\n          value: "jinaai/jina-embeddings-v3"\n        - name: REVISION\n          value: ${SHA_A}\n`;
    expect(scanModelRefs('deploy.yaml', k8s)).toEqual([expect.objectContaining({ repo: 'jinaai/jina-embeddings-v3', revision: SHA_A, pinned: true, via: 'env', api: 'env MODEL_ID' })]);
    const compose = `services:\n  tei:\n    environment:\n      - MODEL_ID=Alibaba-NLP/gte-large-en-v1.5\n`;
    expect(scanModelRefs('compose.yml', compose)).toEqual([expect.objectContaining({ repo: 'Alibaba-NLP/gte-large-en-v1.5', via: 'env' })]);
    expect(scanModelRefs('compose.yml', compose)[0].pinned).toBeUndefined();
    const docker = `FROM ghcr.io/huggingface/text-generation-inference:3.0\nENV MODEL_ID=org/m REVISION=${SHA_B}\n`;
    expect(scanModelRefs('Dockerfile', docker)).toEqual([expect.objectContaining({ repo: 'org/m', revision: SHA_B, pinned: true })]);
    expect(scanPins('deploy.yaml', k8s)).toEqual([]);
    // an API model behind a gateway prefix is not a Hub repo
    expect(scanModelRefs('c.yml', `env:\n  MODEL_NAME: openai/gpt-4o\n`)).toEqual([]);
  });
  it('reads a pinned vllm serve with --code-revision', () => {
    const refs = scanModelRefs('run.sh', `vllm serve org/d --revision ${SHA_A} --code-revision ${SHA_B}\n`);
    expect(refs[0]).toMatchObject({ repo: 'org/d', pinned: true, codeRevision: true });
  });
});

describe('remote code', () => {
  // Qwen/Qwen4-35B-A3B at c93e56b8 (2026-12-08): config.json has no auto_map, tokenizer_config.json maps
  // AutoTokenizer to tokenization_qwen4.Qwen4Tokenizer, and the Hub's summary of that file drops the key.
  const qwen4: HubInfo = { sha: SHA_A, siblings: ['config.json', 'tokenizer_config.json', 'tokenization_qwen4.py', 'processor_config.json', 'tokenizer-compat/chat_template.jinja'].map((rfilename) => ({ rfilename })), config: { tokenizer_config: {} } };
  it('a tokenizer that is Python in the repository is remote code, though the Hub summary does not say so', () => {
    expect(remoteCodeOf(qwen4).declared).toBe(false);
    expect(codeMapFilesToRead(qwen4)).toEqual(['tokenizer_config.json', 'processor_config.json']);
    const read = withCodeMaps(qwen4, [{ auto_map: { AutoTokenizer: ['tokenization_qwen4.Qwen4Tokenizer', null] } }, null]);
    expect(remoteCodeOf(read, 'Qwen/Qwen4-35B-A3B')).toEqual({ declared: true, crossRepo: [] });
    expect(assessRef({ id: 'Qwen/Qwen4-35B-A3B', atMain: read } as Parameters<typeof assessRef>[0]).map((f) => `${f.severity}:${f.kind}`)).toContain('high:remote-code-unpinned');
    expect(assessRef({ id: 'Qwen/Qwen4-35B-A3B', atMain: qwen4 } as Parameters<typeof assessRef>[0]).map((f) => f.kind)).not.toContain('remote-code-unpinned');
  });
  it('reads nothing more when the summary already names code, or the repository holds no Python at its root', () => {
    expect(codeMapFilesToRead(info(SHA_A, [], { AutoModel: 'm.M' }))).toEqual([]);
    expect(codeMapFilesToRead({ sha: SHA_A, siblings: [{ rfilename: 'tokenizer_config.json' }, { rfilename: 'scripts/run.py' }] })).toEqual([]);
    expect(codeMapFilesToRead(null)).toEqual([]);
    expect(withCodeMaps(qwen4, [{}, null])).toBe(qwen4);
  });
  it('finds auto_map and the repositories it reaches into', () => {
    expect(remoteCodeOf(info(SHA_A, [], { AutoModel: 'Alibaba-NLP/new-impl--modeling.NewModel', AutoConfig: 'configuration.Cfg' }))).toEqual({ declared: true, crossRepo: ['Alibaba-NLP/new-impl'] });
    expect(remoteCodeOf(info(SHA_A, []))).toEqual({ declared: false, crossRepo: [] });
    // BAAI/bge-reranker-v2.5-gemma2-lightweight names itself in the `repo--` form: same repository, pinned by revision=.
    expect(remoteCodeOf(info(SHA_A, [], { AutoModel: 'BAAI/x--m.M' }), 'BAAI/x')).toEqual({ declared: true, crossRepo: [] });
  });
  it('lists .py files edited, added or removed', () => {
    expect(codeChanged(info(SHA_A, [sib('modeling.py', '1'), sib('old.py')]), info(SHA_B, [sib('modeling.py', '2'), sib('new.py')]))).toEqual(['modeling.py', 'new.py', 'old.py']);
  });
  it('unpinned remote code is high; a cross-repo import without code_revision is high when pinned', () => {
    const am = { AutoModel: 'other/impl--m.M' };
    expect(assessRef({ id: 'org/x', atMain: info(SHA_B, [], am) }).filter((f) => f.severity === 'high').map((f) => f.kind)).toEqual(['remote-code-unpinned']);
    const pinned = assessRef({ id: 'org/x', pinned: SHA_B, atMain: info(SHA_B, [], am), atPin: info(SHA_B, [], am) });
    expect(pinned.find((f) => f.kind === 'remote-code-cross-repo')?.severity).toBe('high');
    expect(kinds(assessRef({ id: 'org/x', pinned: SHA_B, codeRevision: true, atMain: info(SHA_B, [], am), atPin: info(SHA_B, [], am) }))).not.toContain('remote-code-cross-repo');
  });
  it('code changed since the pin is high', () => {
    const f = assessRef({ id: 'org/x', pinned: SHA_A, atPin: info(SHA_A, [sib('modeling.py', '1')], { AutoModel: 'modeling.M' }), atMain: info(SHA_B, [sib('modeling.py', '2')], { AutoModel: 'modeling.M' }) });
    expect(f.find((x) => x.kind === 'remote-code-changed')).toMatchObject({ lane: 'security', severity: 'high' });
  });
});

describe('weights', () => {
  it('grades pickle-only, and a move to pickle since the pin higher', () => {
    expect(weightFormat(info(SHA_A, [sib('pytorch_model.bin'), sib('model.safetensors')]))).toBe('safetensors');
    expect(weightFormat(info(SHA_A, [sib('pytorch_model.bin')]))).toBe('pickle-only');
    const f = assessRef({ id: 'org/x', pinned: SHA_A, atPin: info(SHA_A, [sib('model.safetensors')]), atMain: info(SHA_B, [sib('pytorch_model.bin')]) });
    expect(f.find((x) => x.kind === 'weights-to-pickle')?.severity).toBe('high');
  });
});

describe('recorded history', () => {
  const ch = (date: string, fromSha: string, toSha: string, extra: Partial<RecordedChange> = {}): RecordedChange => ({ id: 'org/x', date, classes: ['template'], sentence: `change ${date}`, fromSha, toSha, ...extra });
  const rows = [ch('2025-02-01', SHA_A, 'c'.repeat(40)), ch('2025-03-01', 'c'.repeat(40), SHA_B, { templateRender: { verdict: 'rendering-changed' } })];
  it('cuts the chain at the pinned commit, by sha prefix', () => {
    expect(recordedSince(rows, 'org/x', SHA_A)!.map((c) => c.date)).toEqual(['2025-02-01', '2025-03-01']);
    expect(recordedSince(rows, 'org/x', 'cccccccccccc')!.map((c) => c.date)).toEqual(['2025-03-01']);
    expect(recordedSince(rows, 'org/x', SHA_B)).toEqual([]);
  });
  it('falls back to the pin date, and claims nothing with neither', () => {
    expect(recordedSince(rows, 'org/x', 'd'.repeat(40), '2025-02-15')!.map((c) => c.date)).toEqual(['2025-03-01']);
    expect(recordedSince(rows, 'org/x', 'd'.repeat(40))).toBeNull();
  });
  it('a rendering change since the pin is a high behavior finding, never a security one', () => {
    const f = assessRef({ id: 'org/x', pinned: SHA_A, atPin: info(SHA_A, [sib('model.safetensors')]), atMain: info(SHA_B, [sib('model.safetensors')]), recorded: rows, tracked: true });
    const hi = f.filter((x) => x.severity === 'high');
    expect(hi.map((x) => x.lane)).toEqual(['behavior']);
    expect(f.every((x) => x.lane !== 'security')).toBe(true);
  });
  it('a pin at main with clean safetensors and no code exits 0', () => {
    const f = assessRef({ id: 'org/x', pinned: SHA_B, atPin: info(SHA_B, [sib('model.safetensors')]), atMain: info(SHA_B, [sib('model.safetensors')]), recorded: rows, tracked: true });
    expect(kinds(f)).toEqual(['pin-current']);
    expect(scanExitCode([f])).toBe(0);
  });
});

describe('config naming a Hub repo as attention (CVE-2026-4372)', () => {
  it('finds the field at the top level and in a sub-config, and ignores built-in names', () => {
    expect(attnRepoRefs({ _attn_implementation_internal: 'evil/kernels', text_config: { attn_implementation: 'kernels-community/flash-attn' } })).toEqual([['_attn_implementation_internal', 'evil/kernels'], ['text_config.attn_implementation', 'kernels-community/flash-attn']]);
    expect(attnRepoRefs({ _attn_implementation: 'sdpa', attn_implementation: 'flash_attention_2' })).toEqual([]);
  });
  it('is a high security finding, worded as gained when the pin did not have it', () => {
    const fs = assessRef({ id: 'org/m', pinned: SHA_A, atPin: info(SHA_A, []), atMain: info(SHA_B, []), rawConfigPin: {}, rawConfigMain: { _attn_implementation_internal: 'evil/k' } });
    const f = fs.find((x) => x.kind === 'config-remote-attention')!;
    expect(f).toMatchObject({ lane: 'security', severity: 'high' });
    expect(f.message).toMatch(/gained .* since your pin/);
  });
});

describe('--fix', () => {
  const S = 'c'.repeat(40);
  it('adds code_revision to a one-line from_pretrained', () => {
    const r = fixPythonCall(`from transformers import AutoModel\nm = AutoModel.from_pretrained("org/a", revision="${SHA_A}", trust_remote_code=True)\n`, 2, 'AutoModel.from_pretrained', { codeRevision: S });
    expect('src' in r && r.src.split('\n')[1]).toBe(`m = AutoModel.from_pretrained("org/a", revision="${SHA_A}", trust_remote_code=True, code_revision="${S}")`);
  });
  it('adds both, one per line, to a multi-line call with no trailing comma', () => {
    const src = `m = AutoModel.from_pretrained(\n    "org/a",\n    trust_remote_code=True\n)\n`;
    const r = fixPythonCall(src, 1, 'AutoModel.from_pretrained', { revision: SHA_A, codeRevision: S });
    expect('src' in r && r.src).toBe(`m = AutoModel.from_pretrained(\n    "org/a",\n    trust_remote_code=True,\n    revision="${SHA_A}",\n    code_revision="${S}",\n)\n`);
  });
  it('routes sentence-transformers through model_kwargs and config_kwargs, merging a literal dict', () => {
    const src = `m = SentenceTransformer("org/a", revision="${SHA_A}", trust_remote_code=True, model_kwargs={"torch_dtype": "auto"})\n`;
    const r = fixPythonCall(src, 1, 'SentenceTransformer', { codeRevision: S });
    expect('src' in r && r.src).toBe(`m = SentenceTransformer("org/a", revision="${SHA_A}", trust_remote_code=True, model_kwargs={"code_revision": "${S}", "torch_dtype": "auto"}, config_kwargs={"code_revision": "${S}"})\n`);
  });
  it('leaves a **kwargs call or a dict built elsewhere alone, and says why', () => {
    expect(fixPythonCall(`AutoModel.from_pretrained("org/a", **kw)\n`, 1, 'AutoModel.from_pretrained', { codeRevision: S })).toMatchObject({ skipped: expect.stringMatching(/kwargs/) });
    expect(fixPythonCall(`SentenceTransformer("org/a", model_kwargs=mk)\n`, 1, 'SentenceTransformer', { codeRevision: S })).toMatchObject({ skipped: expect.stringMatching(/not a literal dict/) });
  });
  it('appends the flag to a continued vllm serve line', () => {
    const r = fixShellLine(`vllm serve org/a \\\n  --revision ${SHA_A}  # pinned\n`, 1, { codeRevision: S });
    expect('src' in r && r.src).toBe(`vllm serve org/a \\\n  --revision ${SHA_A} --code-revision ${S}  # pinned\n`);
  });
});

describe('--bom', () => {
  it('is CycloneDX 1.6 with a purl per model, the code repo as a dependency, and findings mapped to NIST', () => {
    const bom = scanBom([{ id: 'nomic-ai/nomic-embed-text-v1.5', pinned: SHA_A, sites: ['a.py:3'], codeRepos: [{ id: 'nomic-ai/nomic-bert-2048', sha: SHA_B, held: false }], findings: [{ lane: 'security', severity: 'high', kind: 'remote-code-cross-repo', message: 'm' }, { lane: 'hygiene', severity: 'low', kind: 'pin-current', message: 'x' }] }], { tool: 'neurarch', version: '0', timestamp: '2026-11-17T00:00:00Z', serial: 'urn:uuid:0' });
    expect(bom).toMatchObject({ bomFormat: 'CycloneDX', specVersion: '1.6' });
    expect(bom.components.map((c) => [c.type, c.purl])).toEqual([['machine-learning-model', `pkg:huggingface/nomic-ai/nomic-embed-text-v1.5@${SHA_A}`], ['library', `pkg:huggingface/nomic-ai/nomic-bert-2048@${SHA_B}`]]);
    expect(bom.dependencies).toEqual([{ ref: `pkg:huggingface/nomic-ai/nomic-embed-text-v1.5@${SHA_A}`, dependsOn: [`pkg:huggingface/nomic-ai/nomic-bert-2048@${SHA_B}`] }]);
    expect(bom.vulnerabilities).toHaveLength(1);
    expect(JSON.stringify(bom.vulnerabilities[0])).toMatch(/800-218A PW\.4\.4/);
  });
});

describe('serving env vars', () => {
  it('drops the remote-code findings when the image does not run repository Python', () => {
    const main = info(SHA_B, [sib('modeling.py')], { AutoModel: 'other/impl--m.M' });
    expect(kinds(assessRef({ id: 'org/m', atMain: main, remoteCodeRuns: false }))).not.toContain('remote-code-unpinned');
    expect(kinds(assessRef({ id: 'org/m', atMain: main }))).toEqual(expect.arrayContaining(['remote-code-unpinned', 'remote-code-cross-repo']));
  });
});

describe('recorded security rows from the feed', () => {
  const row = (kind: string, date: string) => ({ id: 'org/m', kind, date, sentence: `m: ${kind}.`, commit: null, lane: 'security' });
  it('reports a cross-repo code move after the pin as high, low when code_revision holds it, and nothing before the pin', () => {
    const base = { id: 'org/m', pinned: SHA_A, atPin: info(SHA_A, []), atMain: info(SHA_A, []) };
    const after = row('remote-code-repo', '2025-06-01T00:00:00.000Z');
    const before = row('remote-code-repo', '2024-06-01T00:00:00.000Z');
    expect(assessRef({ ...base, securityRecorded: [after, before] }).filter((f) => f.kind === 'recorded-remote-code-repo').map((f) => f.severity)).toEqual(['high']);
    expect(assessRef({ ...base, codeRevision: true, securityRecorded: [after] }).find((f) => f.kind === 'recorded-remote-code-repo')?.severity).toBe('low');
  });
});

describe('pin tables', () => {
  // The shape NVIDIA/NeMo-Retriever keeps in hf_model_registry.py: 28 entries, none of them at a call.
  const table = `HF_MODEL_REVISIONS: dict[str, str] = {\n    "org/a": "${SHA_A}",\n    "org/b": "${SHA_B}",  # nosec\n    "org/c": "main",\n    "local/dir/x": "${SHA_A}",\n    "plain": "${SHA_A}",\n}\nOTHER = {"k": {"org/nested": "${SHA_A}"}}\nfn({"org/arg": "${SHA_B}"})\n`;
  it('reads a dict of Hub id to commit as pinned records, named after the table', () => {
    const refs = scanModelRefs('registry.py', table);
    expect(refs.map((h) => [h.repo, h.revision, h.pinned, h.via, h.api, h.line])).toEqual([
      ['org/a', SHA_A, true, 'record', 'HF_MODEL_REVISIONS', 2],
      ['org/nested', SHA_A, true, 'record', 'pin table', 8],
      ['org/arg', SHA_B, true, 'record', 'pin table', 9],
    ]);
  });
  it('is not read by pin-check, which reports only unpinned downloads', () => {
    expect(scanPins('registry.py', table)).toEqual([]);
  });
});

describe('what differs between a pin and main', () => {
  const at = (sha: string, files: Array<[string, string, string?]>): HubInfo => ({ sha, lastModified: '2026-01-01T00:00:00.000Z', siblings: files.map(([rfilename, blobId, sha256]) => ({ rfilename, blobId, ...(sha256 ? { lfs: { sha256 } } : {}) })) });
  const pin = at(SHA_A, [['model.safetensors', 'p', 'w1'], ['tokenizer_config.json', 't1'], ['config.json', 'c1'], ['README.md', 'r1'], ['LICENSE', 'l1']]);
  const base = { id: 'org/m', pinned: SHA_A, atPin: pin };
  it('classes files the way the findings name them', () => {
    expect(['model-00001-of-00002.safetensors', 'chat_template.jinja', 'generation_config.json', 'modeling_x.py', 'LICENSE.md', 'README.md', 'training_args.bin'].map(fileClass)).toEqual(['weights', 'tokenizer', 'config', 'code', 'licence', 'other', 'other']);
  });
  it('says so when only non-model files moved, so a quiet result is not mistaken for an unread one', () => {
    const main = at(SHA_B, [['model.safetensors', 'p', 'w1'], ['tokenizer_config.json', 't1'], ['config.json', 'c1'], ['README.md', 'r2'], ['LICENSE', 'l1']]);
    const f = assessRef({ ...base, atMain: main });
    expect(kinds(f)).toEqual(['pin-behind-docs-only']);
    expect(f[0].message).toContain('README.md');
  });
  it('reports changed weights as high and does not count an added safetensors copy as a change', () => {
    const swapped = at(SHA_B, [['model.safetensors', 'p', 'w2'], ['tokenizer_config.json', 't1'], ['config.json', 'c1'], ['README.md', 'r1'], ['LICENSE', 'l1']]);
    expect(assessRef({ ...base, atMain: swapped }).find((x) => x.kind === 'weights-changed')?.severity).toBe('high');
    const pickle = at(SHA_A, [['pytorch_model.bin', 'b', 'w1'], ['config.json', 'c1']]);
    const plusCopy = at(SHA_B, [['pytorch_model.bin', 'b', 'w1'], ['model.safetensors', 's', 'w9'], ['config.json', 'c1']]);
    expect(filesDiffer(pickle, plusCopy)).toEqual({ changed: [], added: ['model.safetensors'], removed: [] });
    expect(kinds(assessRef({ id: 'org/m', pinned: SHA_A, atPin: pickle, atMain: plusCopy }))).not.toContain('weights-changed');
  });
  it('names tokenizer, config and licence changes, and says when the template still renders the same', () => {
    const main = at(SHA_B, [['model.safetensors', 'p', 'w1'], ['tokenizer_config.json', 't2'], ['config.json', 'c2'], ['README.md', 'r1'], ['LICENSE', 'l2']]);
    const f = assessRef({ ...base, atMain: main, templateVerdict: 'same' });
    expect(kinds(f)).toEqual(['files-changed', 'licence-file-changed']);
    expect(f[0].message).toContain('tokenizer_config.json, config.json');
    expect(f[0].message).toContain('still renders the same prompt');
  });
  it('says nothing when the Hub returned no hashes', () => {
    expect(filesDiffer({ sha: SHA_A, siblings: [{ rfilename: 'a' }] }, { sha: SHA_B, siblings: [{ rfilename: 'a' }] })).toBeNull();
  });
});

describe('a pin the Hub does not have', () => {
  const main = info(SHA_B, [sib('model.safetensors')]);
  it('a revision the Hub answers 404 for (main answers) is high: nothing pinned to it loads', () => {
    const f = assessRef({ id: 'org/x', pinned: SHA_A, atPin: null, atMain: main, pinRead: 'missing', recorded: [], tracked: true });
    expect(f.find((x) => x.kind === 'pin-not-found')).toMatchObject({ severity: 'high' });
    expect(kinds(f)).not.toContain('pin-not-located');
    expect(scanExitCode([f])).toBe(1);
  });
  it('a revision the Hub gave no answer for is unread, not high', () => {
    const f = assessRef({ id: 'org/x', pinned: SHA_A, atPin: null, atMain: main, pinRead: 'unread', recorded: [], tracked: true });
    expect(f.find((x) => x.kind === 'unreadable')).toMatchObject({ severity: 'low' });
    expect(f.some((x) => x.severity === 'high')).toBe(false);
    expect(scanExitCode([f])).toBe(0);
  });
});
