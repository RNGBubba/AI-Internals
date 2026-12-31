# Entry standard

Every dictionary entry answers the same questions in the same order. This makes the reference easy to scan, compare, and validate.

## Required format

Use this exact skeleton:

```md
<a id="canonical-slug"></a>
### Canonical Name

**Family:** Broad group › narrower group  
**Maturity:** Established | Specialized | Research | Hardware-dependent  
**Covers:** canonical name, common aliases, and merged variants

**What it does:** One to three plain sentences that explain the mechanism.

**Improves:** One or two sentences about the capability, quality, speed, stability, or cost that gets better.

**Makes worse:** One or two sentences about a real cost, failure mode, trade-off, or thing that gets harder. Do not invent a downside; name the actual engineering cost.

**Pros:**
- A concrete advantage.
- A second concrete advantage.

**Cons:**
- A concrete cost, limitation, or risk.
- A second concrete cost, limitation, or risk.

**Full description:** Two to four paragraphs of plain prose. Explain how it works, where it sits in a model or system, what it changes, when to use it, when to avoid it, and what to measure. Include a simple equation or shape only when it helps.

**Use it when:** A specific situation where the trade-off is favorable.

**Avoid it when:** A specific situation where the cost or risk is not worth it, or a mitigation that must be added.

**See also:** [Related entry](#related-slug); plain-text name of a related idea from another file.

**Sources:** Author, *Title* (year); standard textbook, official documentation, or other stable reference.
```

## Rules

1. **One canonical concept per entry.** Merge aliases, versions, and minor variants into one entry when they share the same mechanism and trade-offs. List every merged name in **Covers**. Create a separate entry when the variant changes the mechanism, cost, or best use enough to need its own decision.
2. **Keep the heading name short.** Use the most common name. Put abbreviations and alternate names in **Covers**.
3. **Write in plain English.** Define a technical term the first time you use it. Prefer short sentences and active voice. Do not use marketing language.
4. **Be specific about trade-offs.** "Makes worse" and **Cons** must name a real cost, such as memory, latency, quality loss, instability, evaluation difficulty, or operational risk. Do not write "no disadvantages."
5. **Describe the mechanism, not just the benefit.** A reader should understand what happens inside the model or system after reading **Full description**.
6. **Do not overclaim.** Research ideas are labeled **Research**. Hardware-specific features are labeled **Hardware-dependent**. Do not claim that a method always improves quality or always makes something faster.
7. **Cite conservatively.** Use real books, papers, standards, or official documentation. Do not invent URLs, arXiv IDs, benchmark numbers, or years. A plain citation without a URL is better than a wrong link.
8. **Link within the same file only.** In **See also**, use at least one `[Entry name](#slug)` link to another entry in the same file. Mention related ideas from other files as plain text. The generated master index handles cross-file links.
9. **Use stable slugs.** Slugs use lowercase ASCII letters, digits, and hyphens only. Each slug is unique across the whole dictionary. The slug should match the heading, for example `Batch Normalization` becomes `batch-normalization`.
10. **Aim for 130–230 words per entry.** The minimum is 120 words for the complete entry and 55 words for **Full description**. Depth matters more than padding.

## Maturity labels

| Label | Meaning |
|---|---|
| **Established** | Widely used, well documented, or a standard baseline. |
| **Specialized** | Useful for a particular data type, workload, or constraint. |
| **Research** | Promising or active research; not yet a safe default in production. |
| **Hardware-dependent** | The benefit depends strongly on specific hardware, kernel support, or software support. |

## Quality checklist

- [ ] Every name from the assigned seed sections appears in a heading or in **Covers**.
- [ ] The entry explains what happens internally, not only what the method is called.
- [ ] **Improves** and **Makes worse** describe different sides of the trade-off.
- [ ] **Pros** and **Cons** each have at least two concrete bullets.
- [ ] **Full description** is at least 55 words and explains when and how to use the idea.
- [ ] **See also** has at least one valid same-file link.
- [ ] **Sources** contains at least one plausible, non-fabricated reference.
- [ ] The file contains one `#` title and a short introduction before the entries.
- [ ] The file passes `python3 scripts/validate_dictionary.py`.

## Example

```md
<a id="residual-connection"></a>
### Residual Connection

**Family:** Network structure › Connectivity  
**Maturity:** Established  
**Covers:** residual connection, skip connection, residual block, residual path

**What it does:** Adds the input of a block to the block's output, so the block learns a change to the representation instead of a complete replacement.

**Improves:** Makes deep networks easier to optimize because gradients and identity information can travel through a short path.

**Makes worse:** Adds memory traffic and can carry stale or noisy features forward. The extra path also makes attribution harder because a prediction may come from either branch.

**Pros:**
- Enables much deeper stacks than a plain feed-forward network.
- Is simple and cheap compared with most architectural changes.

**Cons:**
- Keeps extra activation tensors alive during training.
- Can hide which branch caused a prediction or a failure.

**Full description:** A residual block computes `y = x + F(x)`, where `x` is the input, `F` is a learned transformation, and `y` is passed to the next stage. The shortcut gives the gradient a direct route backward and lets the block focus on learning a correction. In very deep stacks, this avoids the optimization problems that made earlier plain networks hard to train. Residual paths are now standard in convolutional networks, Transformers, and diffusion denoisers. They are not free: the added tensors cost memory, and the model's behavior becomes a sum of many paths. When debugging, use ablations or attribution methods to check whether a residual branch matters for the task.

**Use it when:** You need to train a deep stack and want a stable default connection between blocks.

**Avoid it when:** The block's input and output have incompatible shapes, unless you add a projection; and do not treat the shortcut as a substitute for fixing unstable normalization or learning rates.

**See also:** [Highway Network](#highway-network); Batch Normalization; Layer Normalization

**Sources:** He, Zhang, Ren & Sun, *Deep Residual Learning for Image Recognition* (2016); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6.
```
