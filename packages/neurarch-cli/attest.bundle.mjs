// src/utils/attestation/index.ts
var STATEMENT_TYPE = "https://in-toto.io/Statement/v1";
var PREDICATE_TYPE = "https://in-toto.io/attestation/test-result/v0.1";
var EXTENSION_FIELD = "neurarchPrecheck";
var ATTESTATION_SCHEMA_ID = "https://neurarch.com/schema/precheck-attestation-v1.json";
var MODEL_SIGNING_PREDICATE_TYPE = "https://model_signing/signature/v1.0";
var MT_IGNORE_PATHS = [".git", ".gitattributes", ".github", ".gitignore"];
function cmpCodePoints(a, b) {
  const A = Array.from(a);
  const B = Array.from(b);
  for (let i = 0; i < Math.min(A.length, B.length); i++) {
    const x = A[i].codePointAt(0);
    const y = B[i].codePointAt(0);
    if (x !== y) return x < y ? -1 : 1;
  }
  return A.length - B.length;
}
function compareManifestPaths(a, b) {
  const A = a.split("/");
  const B = b.split("/");
  for (let i = 0; i < Math.min(A.length, B.length); i++) {
    const c = cmpCodePoints(A[i], B[i]);
    if (c !== 0) return c;
  }
  return A.length - B.length;
}
var HEX = /^[0-9a-f]{64}$/;
function hexToBytes(hex) {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}
function isIgnoredByDefault(path) {
  const top = path.split("/")[0];
  return MT_IGNORE_PATHS.includes(top);
}
function manifestFiles(files, extraIgnored = []) {
  const seen = /* @__PURE__ */ new Set();
  const out = [];
  for (const f of files) {
    const p = f.path.replace(/^\.\//, "");
    if (!p || p.startsWith("/") || p.split("/").includes("..")) throw new Error(`not a path relative to the model root: ${f.path}`);
    if (isIgnoredByDefault(p) || extraIgnored.includes(p)) continue;
    const d = f.sha256.toLowerCase();
    if (!HEX.test(d)) throw new Error(`not a sha256 hex digest for ${p}: ${f.sha256}`);
    if (seen.has(p)) throw new Error(`duplicate path in the manifest: ${p}`);
    seen.add(p);
    out.push({ path: p, sha256: d });
  }
  return out.sort((a, b) => compareManifestPaths(a.path, b.path));
}
function modelRootDigest(files, sha256) {
  const sorted = manifestFiles(files);
  const buf = new Uint8Array(sorted.length * 32);
  sorted.forEach((f, i) => buf.set(hexToBytes(f.sha256), i * 32));
  return sha256(buf);
}
function canonicalJson(value) {
  const norm = (v) => {
    if (v === null || typeof v !== "object") {
      if (typeof v === "number" && !Number.isFinite(v)) return null;
      return v;
    }
    if (Array.isArray(v)) return v.map((x) => x === void 0 ? null : norm(x));
    const o = {};
    for (const k of Object.keys(v).sort()) {
      const x = v[k];
      if (x !== void 0) o[k] = norm(x);
    }
    return o;
  };
  return JSON.stringify(norm(value), null, 2) + "\n";
}
var round = (x, digits = 3) => typeof x === "number" && Number.isFinite(x) ? Number(x.toFixed(digits)) : void 0;
var verdictOf = (fs) => (fs ?? []).some((f) => f.severity === "block") ? "block" : (fs ?? []).some((f) => f.severity === "warn") ? "warn" : "pass";
var cardGb = (name) => {
  const m = /(\d+(?:\.\d+)?)\s*GB/i.exec(String(name ?? ""));
  return m ? Number(m[1]) : Number.POSITIVE_INFINITY;
};
function summarizeVerdicts(run) {
  const out = {};
  if (run.params != null) out.params = { derived: run.params };
  const c = run.cost;
  if (c && typeof c === "object") {
    out.training = {
      peakGb: round(c.peakGb),
      upperGb: round(c.peakGbUpper),
      // The conservative pick (upper bound x headroom), then the point estimate's.
      smallestCard: c.smallestSafeGpu ?? null,
      smallestCardAtEstimate: c.smallestFitGpu ?? c.fitsGpu ?? null,
      seqLen: c.seqLen ?? void 0,
      attention: c.attention ?? void 0,
      estCostUsd: round(c.estCostUsd, 2)
    };
  }
  const ip = run.inference;
  if (ip && typeof ip === "object") {
    const fits = Array.isArray(ip.fits) ? ip.fits : [];
    const smallest = fits.filter((g) => g.fits).sort((a, b) => cardGb(a.gpu) - cardGb(b.gpu))[0];
    out.inference = {
      peakGb: round(ip.peakGb),
      smallestCard: smallest ? smallest.gpu : null,
      batch: ip.batch ?? void 0,
      promptTokens: ip.promptTokens ?? void 0,
      genTokens: ip.genTokens ?? void 0,
      precision: ip.precision ?? void 0
    };
  }
  if (run.serve) {
    const r = run.serve.resolved ?? {};
    out.serve = {
      verdict: verdictOf(run.serve.findings),
      engine: run.engine ?? run.serve.engine,
      engineVersion: r.engineVersion ?? null,
      engineVersionAssumed: r.engineVersionAssumed ?? void 0,
      gpu: r.gpu ?? null,
      gpus: r.gpus ?? void 0,
      tp: r.tp ?? void 0,
      pp: r.pp ?? void 0,
      dp: r.dp ?? void 0
    };
  }
  if (run.layout) {
    const r = run.layout.resolved ?? {};
    const L = run.layoutSpec ?? {};
    out.layout = {
      verdict: verdictOf(run.layout.findings),
      tp: L.tp ?? void 0,
      pp: L.pp ?? void 0,
      dp: L.dp ?? void 0,
      cp: L.cp ?? void 0,
      ep: L.ep ?? void 0,
      gpu: r.gpu ?? null,
      worldSize: r.worldSize ?? void 0
    };
  }
  if (run.dataFit) out.dataFit = { verdict: verdictOf(run.dataFit.findings) };
  if (run.change && typeof run.change === "object") out.change = { gate: run.change.gate?.ok ? "approved" : "refused" };
  return out;
}
function testLists(run, findings) {
  const failed = /* @__PURE__ */ new Set();
  const warned = /* @__PURE__ */ new Set();
  for (const f of findings) {
    const level = f.effective ?? f.severity;
    if (level === "off" || level === "info") continue;
    const gates = f.gates ?? level === "block";
    if (level === "block" && gates) failed.add(f.rule);
    else warned.add(f.rule);
  }
  const passed = /* @__PURE__ */ new Set();
  const slug = (c) => c.trim().toLowerCase().replace(/[^a-z0-9_.:-]+/g, "-");
  const ran = (ns, checked) => {
    if (checked && checked.length) for (const c of checked) passed.add(`${ns}/${slug(c)}`);
    else passed.add(ns);
  };
  if (run.layout) ran("layout", run.layout.checked);
  if (run.serve) ran("serve", run.serve.checked);
  if (run.dataFit) ran("data-fit", run.dataFit.checked);
  if (run.lint) ran("lint", void 0);
  if (run.cost) ran("memory", ["training-peak"]);
  if (run.inference) ran("memory", ["inference-peak"]);
  if (run.change) ran("change", ["gate"]);
  const stem = (r) => r.split("-")[0];
  for (const r of [...failed, ...warned]) {
    for (const p of [...passed]) if (p === r || stem(p) === stem(r) || p === r.split("/")[0]) passed.delete(p);
  }
  for (const r of failed) warned.delete(r);
  const sort = (s) => [...s].sort();
  return { passed: sort(passed), warned: sort(warned), failed: sort(failed) };
}
function resultOf(exitCode, lists) {
  if (exitCode !== 0 || lists.failed.length) return "FAILED";
  return lists.warned.length ? "WARNED" : "PASSED";
}
function buildStatement(input) {
  const s = input.subject;
  const files = manifestFiles(s.files, s.extraIgnored ?? []);
  if (!files.length) throw new Error("no files to attest: the subject has no digests");
  const root = modelRootDigest(files, input.sha256);
  const lists = testLists(input.run, input.findings);
  const result = resultOf(input.exitCode, lists);
  const ignorePaths = [...MT_IGNORE_PATHS, ...s.extraIgnored ?? []].sort();
  const subject = [
    // model-transparency's subject, byte for byte: the model name and the root digest.
    { name: s.modelName, digest: { sha256: root } },
    // Then every file, so `gh attestation verify config.json` finds the record by the file's own digest.
    ...files.map((f) => ({ name: f.path, digest: { sha256: f.sha256 } }))
  ];
  const configuration = [
    { name: input.tool.name, uri: `pkg:npm/${input.tool.name}@${input.tool.version}` },
    ...[...input.tool.files].sort((a, b) => compareManifestPaths(a.path, b.path)).map((f) => ({ name: `${input.tool.name}/${f.path}`, digest: { sha256: f.sha256 } })),
    ...[...input.inputs ?? []].sort((a, b) => a.role + a.path < b.role + b.path ? -1 : 1).map((i) => ({ name: i.path, digest: { sha256: i.sha256 }, annotations: { role: i.role } }))
  ];
  const findings = [...input.findings].map((f) => ({
    rule: f.rule,
    checker: f.checker,
    severity: f.severity,
    title: f.title,
    effective: f.effective,
    gates: f.gates,
    waived: f.waived || void 0,
    baseline: f.baseline
  })).sort((a, b) => a.rule === b.rule ? a.title < b.title ? -1 : a.title > b.title ? 1 : 0 : a.rule < b.rule ? -1 : 1);
  const ext = {
    schema: ATTESTATION_SCHEMA_ID,
    command: input.run.command,
    model: input.run.model,
    argv: input.argv,
    tool: { name: input.tool.name, version: input.tool.version },
    exitCode: input.exitCode,
    verdicts: summarizeVerdicts(input.run),
    findings,
    subjectSource: {
      kind: s.kind,
      modelName: s.modelName,
      repo: s.repo,
      revision: s.revision,
      // What model-transparency would write as `serialization`, so its
      // manifest can be rebuilt from this record and the root compared.
      serialization: { method: "files", hash_type: "sha256", allow_symlinks: !!s.followedSymlinks, ignore_paths: ignorePaths },
      modelSigningPredicateType: MODEL_SIGNING_PREDICATE_TYPE,
      rootDigest: { sha256: root },
      files: files.length
    },
    time: input.time
  };
  return {
    _type: STATEMENT_TYPE,
    subject,
    predicateType: PREDICATE_TYPE,
    predicate: {
      result,
      configuration,
      url: input.url,
      passedTests: lists.passed,
      warnedTests: lists.warned,
      failedTests: lists.failed,
      [EXTENSION_FIELD]: ext
    }
  };
}
var CYCLONEDX_SPEC_VERSION = "1.6";
var NEURARCH_PROPERTIES = {
  "neurarch:precheck:result": "PASSED, WARNED or FAILED: the in-toto test-result value of the same run.",
  "neurarch:precheck:command": "Which pre-check ran: check, layout, serve-check or policy-apply.",
  "neurarch:precheck:tool_version": "The neurarch CLI version that produced the values.",
  "neurarch:subject:root_sha256": "model-transparency root digest over the model files (the subject of a model_signing signature).",
  "neurarch:subject:revision": "Hub commit the file digests were read at, when the model came from the Hugging Face Hub.",
  "neurarch:params:derived": "Parameter count derived from config.json alone.",
  "neurarch:training:peak_gb": "Predicted training peak memory in GB for one unsharded copy (derived from the config, not measured).",
  "neurarch:training:peak_upper_gb": "The training peak times the held-out calibration multiplier.",
  "neurarch:training:smallest_card": "Smallest listed card that holds the upper-bound training peak with 1.15x headroom.",
  "neurarch:inference:peak_gb": "Predicted inference peak (weights plus KV cache) in GB.",
  "neurarch:inference:smallest_card": "Smallest listed card that holds the inference peak with headroom.",
  "neurarch:serve:verdict": "pass, warn or block: whether the serving launch is predicted to start and hold what it promises.",
  "neurarch:serve:engine": "vllm, sglang or llamacpp.",
  "neurarch:serve:engine_version": "The engine release whose defaults and tables were applied.",
  "neurarch:layout:verdict": "pass, warn or block: whether the TP / PP / DP split is legal and balanced.",
  "neurarch:layout:tp_pp_dp": "The parallel split checked, as TPxPPxDP."
};
function buildCycloneDx(input) {
  const st = input.statement;
  const ext = st.predicate[EXTENSION_FIELD];
  const v = ext.verdicts;
  const props = [
    ["neurarch:precheck:result", st.predicate.result],
    ["neurarch:precheck:command", ext.command],
    ["neurarch:precheck:tool_version", ext.tool.version],
    ["neurarch:subject:root_sha256", ext.subjectSource.rootDigest.sha256],
    ["neurarch:subject:revision", ext.subjectSource.revision],
    ["neurarch:params:derived", v.params?.derived],
    ["neurarch:training:peak_gb", v.training?.peakGb],
    ["neurarch:training:peak_upper_gb", v.training?.upperGb],
    ["neurarch:training:smallest_card", v.training?.smallestCard],
    ["neurarch:inference:peak_gb", v.inference?.peakGb],
    ["neurarch:inference:smallest_card", v.inference?.smallestCard],
    ["neurarch:serve:verdict", v.serve?.verdict],
    ["neurarch:serve:engine", v.serve?.engine],
    ["neurarch:serve:engine_version", v.serve?.engineVersion],
    ["neurarch:layout:verdict", v.layout?.verdict],
    ["neurarch:layout:tp_pp_dp", v.layout ? [v.layout.tp ?? 1, v.layout.pp ?? 1, v.layout.dp ?? 1].join("x") : void 0]
  ];
  const properties = props.filter(([, value]) => value !== void 0 && value !== null && value !== "").map(([name2, value]) => ({ name: name2, value: String(value) })).sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
  const name = ext.subjectSource.repo ?? ext.subjectSource.modelName;
  const ref = `model:${name}`;
  const component = {
    type: "machine-learning-model",
    "bom-ref": ref,
    name,
    ...ext.subjectSource.revision ? { version: ext.subjectSource.revision } : {},
    ...input.purl ? { purl: input.purl } : {},
    properties
  };
  const files = st.subject.slice(1).map((s) => ({
    type: "file",
    "bom-ref": `${ref}#${s.name}`,
    name: s.name,
    hashes: [{ alg: "SHA-256", content: s.digest.sha256 }]
  }));
  if (files.length) component.components = files;
  return {
    bomFormat: "CycloneDX",
    specVersion: CYCLONEDX_SPEC_VERSION,
    version: 1,
    metadata: {
      ...input.time ? { timestamp: input.time } : {},
      tools: { components: [{ type: "application", name: ext.tool.name, version: ext.tool.version }] }
    },
    components: [component]
  };
}
function huggingfacePurl(repo, revision) {
  const [ns, ...rest] = repo.split("/");
  const enc = (x) => encodeURIComponent(x);
  const path = rest.length ? `${enc(ns)}/${rest.map(enc).join("/")}` : enc(ns);
  return `pkg:huggingface/${path}${revision ? `@${enc(revision)}` : ""}`;
}
function checksumsFor(st) {
  return st.subject.map((s) => `${s.digest.sha256}  ${s.name}`).join("\n") + "\n";
}
export {
  ATTESTATION_SCHEMA_ID,
  CYCLONEDX_SPEC_VERSION,
  EXTENSION_FIELD,
  MODEL_SIGNING_PREDICATE_TYPE,
  MT_IGNORE_PATHS,
  NEURARCH_PROPERTIES,
  PREDICATE_TYPE,
  STATEMENT_TYPE,
  buildCycloneDx,
  buildStatement,
  canonicalJson,
  checksumsFor,
  compareManifestPaths,
  huggingfacePurl,
  isIgnoredByDefault,
  manifestFiles,
  modelRootDigest,
  resultOf,
  summarizeVerdicts,
  testLists
};
