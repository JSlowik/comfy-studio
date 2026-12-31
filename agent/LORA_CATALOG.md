# Studio: one-request LoRA stacks

Studio reads `lora-catalog.json` from the parent of this checkout. The catalog is shared with ComfyStudio. Neither tool below installs weights, writes the catalog, starts a render, or selects defaults for later calls.

1. `lora_catalog()` lists metadata. `lora_catalog(key=...)` resolves a versioned ID or unique alias and checks the local file size and SHA-256. A successful lookup does **not** mean the entry is usable: inspect `blocked`, `path_warning` and `render_tested`. If a legacy flat selector is missing, inspection can identify a matching file in the model family’s subfolder by digest. Rendering never substitutes that file.
2. `check_loras(workflow=..., loras=..., lora_sampling=...)` returns a resolved `lora_plan` or an error. In live mode it also checks the selected ComfyUI server’s `LoraLoaderModelOnly` choices. `server_checked=false` is not proof of live readiness. This check does not load weights or predict image quality.
3. Pass the same request fields to the target tool, **not** the entire plan. Studio rechecks them. Omitting the stack leaves the normal graph intact, even if the catalog is offline. For an A/B comparison keep seed, references and prompt fixed and change only one strength. Review the saved `lora_plan` with the seed.

## Fields

- `make_still` and `edit_picture` take MiniMax H3 Image weights. `render_shot` takes MiniMax H3 Video weights and retains its own sampling recipe. No scene-wide stack.
- `loras` is ordered, with at most eight items. For example, `[{"id":"soft_light","strength":0.45},{"id":"film_grain","preset":"subtle"}]` uses illustrative aliases, not installed models. Explicit strength wins over the named local preset, then the publisher’s `model_strength.start`. A missing strength with no default is an error.
- Image sampling is opt-in. `lora_sampling={"recommended":true}` uses supported publisher values (`sampler`, `scheduler`, `cfg`, `steps`). A named preset overrides its publisher values. Explicit request fields override both and can settle conflicting recommendations. Prompt cues and resolution are advisory, not automatic changes.
- Schema v1 uses `entries` with unique IDs and optional `aliases`, `local_presets`, and `compatibility.workflows` / `compatibility.conflicts`. Only Studio-enabled, explicitly safe, compatible catalog entries with matching local safetensors are eligible. Disabled files, ambiguous aliases, duplicate weights, unexpected paths and unsupported settings fail closed. Stock Studio loaders remain in the graph.

Run `python -B -m unittest test_catalog_loras` from `agent/` using the Studio environment. Tests use temporary fixtures and inspect the graphs at the queue boundary without submitting them. Reload the Studio MCP process after a Python update; changes to catalog data alone are read on the next call.
