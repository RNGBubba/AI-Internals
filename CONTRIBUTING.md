# Contributing to AI-Internals

AI-Internals is a reference, not a list of links. A useful contribution explains a mechanism and its trade-offs in a way another engineer can act on.

## Ways to contribute

- **Add a missing internal or external.** Add a canonical entry in the right file, with all required fields.
- **Improve an existing entry.** Fix an error, sharpen a trade-off, add a missing failure mode, or improve an example.
- **Merge or clarify variants.** Put aliases and minor variants in **Covers** with a clear distinction in **Full description**.
- **Correct a source.** Replace a weak citation with a real paper, textbook, standard, or official documentation reference.
- **Improve navigation or tooling.** Indexes, scripts, and documentation are welcome if they keep the dictionary consistent.

## Before you write

1. Search [INDEX.md](INDEX.md) and [catalog.json](catalog.json) for the term and its aliases. Use your browser's search or:
   ```bash
   rg -i "term name" dictionary docs
   ```
2. Decide what the idea is: an architecture, a layer, an objective, an optimizer, an inference method, a system component, a safety control, or a classical/symbolic method.
3. Read [docs/entry-standard.md](docs/entry-standard.md). The template is required, not optional.
4. Read the [mental model](docs/mental-model.md) if you are not sure which file owns the topic.

## Adding an entry

1. Pick the best subject file under [`dictionary/`](dictionary). Keep related entries near each other in the file.
2. Add an anchor and heading with a unique lowercase slug:
   ```md
   <a id="example-internal"></a>
   ### Example Internal
   ```
3. Fill every required field:
   - **Family**
   - **Maturity**: `Established`, `Specialized`, `Research`, or `Hardware-dependent`
   - **Covers**: the canonical name, aliases, and merged variants
   - **What it does**
   - **Improves**
   - **Makes worse**
   - **Pros**: at least two concrete bullets
   - **Cons**: at least two concrete bullets
   - **Full description**: at least 55 words; explain the mechanism, where it sits, when to use it, and what to measure
   - **Use it when**
   - **Avoid it when**
   - **See also**: at least one valid same-file link (`[Other entry](#other-slug)`)
   - **Sources**: at least one real reference
4. The complete entry must be at least 120 words. Aim for 130–230 words of useful content.
5. Run the checks and regenerate the generated files:
   ```bash
   python3 scripts/validate_dictionary.py
   python3 scripts/build_index.py
   ```

## Combining variants

Many names in AI describe small changes to one mechanism. Do not create separate entries for every version. Combine variants when they share the same core mechanism and broadly similar trade-offs, and list every name in **Covers**.

Create a separate canonical entry when the difference changes at least one of these:

- the core computation or information flow;
- the training objective or data requirement;
- the memory, compute, or latency cost enough to change a design choice;
- the main failure mode or safety risk;
- the evaluation needed to tell whether it works.

For example, several ReLU-like activations can live under one **ReLU Family** entry if their differences are clearly explained. A full attention mechanism and a linear-time approximation need separate entries because their costs and failure modes differ.

## Writing rules

- **Plain English.** Define technical terms the first time you use them. Prefer short sentences and active voice. Avoid marketing language such as "revolutionary", "game-changing", or "unlimited".
- **Mechanism first.** A reader should learn what happens inside the model or system, not only what benefit the vendor claims.
- **Real trade-offs.** **Makes worse** and **Cons** must name a genuine cost, failure mode, constraint, or thing that gets harder. Do not write "none" or "no disadvantages".
- **No invented evidence.** Do not invent URLs, arXiv IDs, DOIs, publication years, benchmark scores, or speedup numbers. A plain citation without a link is better than a broken or fake one.
- **Label maturity honestly.** Use **Research** for speculative or unproven ideas and **Hardware-dependent** for gains that need specific hardware or kernels.
- **Do not overclaim speed or quality.** State the conditions (model, hardware, batch size, lengths, precision, baseline) when a numerical claim is essential.
- **Keep file links local.** **See also** links must point to entries in the same file. Name cross-file concepts as plain text; the generated index links every entry.
- **Do not duplicate canonical entries.** The validator rejects duplicate titles and slugs across files. If your term is already canonical elsewhere, either improve that entry or fold your concept into **Covers** with a distinct name and role.

## Generated files

Do not edit these by hand:

- `INDEX.md`
- `catalog.json`

Both are generated from the dictionary Markdown by `python3 scripts/build_index.py`. CI or a reviewer should see them updated in the same change as the dictionary edit.

## Pull request checklist

- [ ] The change is focused and the entry or fix is accurate.
- [ ] Every seed/alias name covered by the entry appears in **Covers**.
- [ ] **Improves** and **Makes worse** describe different sides of the trade-off.
- [ ] **Pros** and **Cons** each have at least two concrete bullets.
- [ ] **Full description** explains the mechanism and when to use or avoid it.
- [ ] **Sources** are real and conservative; no invented URLs, IDs, or numbers.
- [ ] `python3 scripts/validate_dictionary.py` passes.
- [ ] `python3 scripts/build_index.py` has been run and its output is included.

## Reporting problems

Open an issue with the entry name, file link, the sentence or claim that is wrong, and a real source if you have one. Small corrections can be sent as a pull request directly. For safety-relevant errors, be specific about the deployment context and avoid posting harmful operational details.
