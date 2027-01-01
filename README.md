# neurarch

Source of the [`neurarch`](https://www.npmjs.com/package/neurarch) command line tool: the release gate
for the open-weight models you run yourself.

```bash
npx neurarch gate .
```

It reads a repository's code, launch scripts and manifests and answers three questions before a model
change ships, without running the model:

1. **The exact weights and code.** Every Hugging Face model the code pulls, whether it is pinned to a
   commit, whether it runs Python from the model repository, and what changed upstream since the pin.
2. **A model that fits the GPU.** Every `vllm serve` or SGLang launch, checked against the model's own
   `config.json` on the card you name.
3. **A prompt that renders the same.** The chat template as the engine sends it, against the reference.

The package, its commands and its documentation are in [`packages/neurarch-cli`](packages/neurarch-cli).
Docs: <https://www.neurarch.com/docs/cli>.

## What is here

This is version 0.5.10. The tree holds every source file that goes into the three bundles the npm
package ships (106 files), at the paths they have in Neurarch's own repository, plus 42 of their
unit tests. It is written by a script from that repository on each release, so it is a mirror: the
history here is one commit per release.

```bash
npm install
npm run build      # rebuilds packages/neurarch-cli/*.bundle.mjs from the sources here
npm test
node packages/neurarch-cli/bin/neurarch.mjs gate .
```

The built bundles are committed, so the last two lines work without the first two.

## What is not here

The web app, the hosted API, the daily tracker that produces the change record at
<https://www.neurarch.com/changes/>, the Kubernetes admission server and the admission ledger service
live elsewhere. The CLI reads the published change record over HTTPS; it does not need the rest.

## Contributing

Issues are welcome here, especially a model, launch line or file layout the gate reads wrongly: say
what you ran and what it printed. A pull request is welcome too; it is applied to the upstream
repository and comes back in the next release, with you credited in the commit.

## Licence

Apache-2.0. Third-party notices are in [`packages/neurarch-cli/NOTICE`](packages/neurarch-cli/NOTICE).
