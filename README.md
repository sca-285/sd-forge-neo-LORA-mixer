# Stable Diffusion LoRA Mixer for Forge Classic (Neo), Forge, reForge

A LoRA list for Forge, reForge and Forge Classic (Neo), in the spirit of
rgthree's **Power Lora Loader** for ComfyUI, with **block weights** built in:
each LoRA is a row you can switch on and off, weight, reorder or remove, and
limit to parts of the model (for example only its style, or leave the text
encoder alone), without editing `<lora:...>` tags by hand.

At generation the rows that are on become ordinary `<lora:name:weight>` tags at
the end of the prompt, before the WebUI reads extra networks from it. The image
therefore carries exactly what a typed tag would give: the tags in the prompt,
`Lora hashes` in PNG info, and so Civitai and other sites recognise the LoRAs.
Generating never edits your prompt box.

<img src="docs/block-weights.webp" width="640" alt="The LoRA list, with the block weights of one LoRA open">

<img src="docs/add-lora.webp" width="640" alt="Add LoRA: search, favourites, recent and folders">

## Install

WebUI → Extensions → Install from URL → this repo → Apply and restart.

Works on Gradio 3.41 (Forge, older reForge), 4.40 (Neo) and 6 (current reForge).
On Gradio 6 the img2img tab and a closed accordion are built only when first
opened, so the mixer's list appears the first time you open its accordion.

```bash
git clone https://github.com/sca-285/sd-forge-neo-LORA-mixer.git
```

## Using it

```
[x] LoRA Mixer
    [ ] Floating window
    [+ Add LoRA]  2 of 3 on                     [split] [all on/off]
    ⋮⋮ (o) [thumb] detail_tweaker    [-] 0.8 [+]   [blocks] [tag] [x]
    ⋮⋮ (o) [thumb] Film Look v2      [-] 0.6 [+]   [blocks] [tag] [x]
         film grain · cinematic · analog · Add all
```

- **Add LoRA** opens a searchable list with thumbnails, built for thousands of
  LoRAs:
  - Search matches the name, the folder and the trigger words; every word must
    match, `_ - .` count as spaces, and matches in the name come first.
  - Filter by **folder** (subfolders included), show only **★ favorites**
    (click ☆ on a LoRA) or **Recent** ones; order by folder, name or newest.
  - **List / grid** view (grid shows bigger previews).
  - Keyboard: **↑ ↓ PgUp PgDn** move, **Enter** adds, **Shift+Enter** (or
    Shift/Ctrl+click) adds and keeps the list open to add several, **Esc** closes.
  - The refresh button rescans the LoRA folders.

  Only the rows in view are drawn and previews are served as small cached
  thumbnails, so the list stays fast. The list is read in the background at
  start-up; file headers and `.civitai.info` files are cached in `cache/` and
  read again only for new or changed files.
- Click a LoRA's **name** to swap it for another; drag the **⋮⋮** handle to
  reorder; the switch turns a row off without removing it.
- The weight starts at the LoRA's *preferred weight* (set in the sidebar's
  metadata editor) or the WebUI default. **−/+** step by 0.05; type any value.
- **Split** (the sliders icon) gives each row separate **TE** (text encoder)
  and **UNet** weights, written as `<lora:name:te:unet>`.
- The **tag** button shows the trigger words, from the LoRA's *activation text*
  or a Civitai `.civitai.info` file next to it. Click one to add it to the
  prompt, or **Add all**. Words already in the prompt are dimmed.
- The **blocks** button opens the block weights of that LoRA (see below). It
  is highlighted when the LoRA has block weights.
- **Floating window** moves the list into a window you can drag and resize,
  kept per tab (txt2img, img2img) and shown only on its own tab. Its switch is
  the same as the accordion's checkbox; the dock button puts it back. Position
  and size are remembered in the browser.

A LoRA that is also typed in the prompt is not added a second time (the console
says so).

**Send to img2img / inpaint** copies the prompt box, which never holds the
mixer's LoRAs, so the mixer copies its list to img2img along with it (replacing
img2img's list) and switches LoRA Mixer on there.

## Block weights

### SD 1.x and SDXL

A LoRA touches the text encoder and every block of the UNet. Block weights
scale each part separately: 0 leaves it out, 1 is the normal strength, and the
row's own weight still multiplies everything.

| Layout | Values, in order |
|---|---|
| SDXL (12) | TE, IN04, IN05, IN07, IN08, MID, OUT00, OUT01, OUT02, OUT03, OUT04, OUT05 |
| SD 1.x (17) | TE, IN01, IN02, IN04, IN05, IN07, IN08, MID, OUT03 … OUT11 |

These are the blocks with attention layers, the usual layouts of block-weight
tools, so values written in a prompt stay portable. The full layouts (SDXL 20,
SD 1.x 26) are accepted too. Blocks a short layout leaves out hold only
convolutions (used by LoCon / LyCORIS); they follow the nearest listed block
on the same side, so "output blocks only" means all of them.

The editor opens on the loaded model's layout and offers presets:

| Preset | What it keeps |
|---|---|
| All | everything (the same as no block weights) |
| No Text Encoder (−TE) | the image model only; prompt words keep their usual meaning |
| Composition (IN + MID) | input and middle blocks: layout, pose, shapes |
| Detail & Style (OUT) | output blocks: texture, colour, rendering |
| Style Only (OUT01) | SDXL: the block where the B-LoRA paper found style |
| Content Only (OUT00) | SDXL: the block where B-LoRA found the subject's content |
| Content + Style (OUT00 + OUT01) | SDXL: OUT00 and OUT01 |
| Without Style (−OUT01) | SDXL: everything but the style block |
| Without Content (−OUT00) | SDXL: everything but the content block |
| Composition + Content (IN + MID + OUT00) | SDXL: input, middle and OUT00 (layout, pose, subject; not the LoRA's style) |
| Composition + Style (IN + MID + OUT01) | SDXL: input, middle and OUT01 (layout and look; not its subject) |
| Without Fine Detail (−OUT02–05) | SDXL: drops the last output blocks |
| Fine Detail Only (OUT02–05) | SDXL: only the last output blocks (texture, small detail) |
| Composition / Detail & Style, No Text Encoder | The same as Composition / Detail & Style with TE at 0 |

The last three come from research on LoRAs trained for that split
([B-LoRA](https://b-lora.github.io/B-LoRA/), Frenkel et al., 2024); with an
ordinary LoRA they are an approximation worth trying, not a guarantee.

### Transformer models (Flux, Chroma, Anima, Qwen-Image, Z-Image, Wan, …)

These have no fixed layout, so the mixer counts the loaded model's blocks and
names them by the part of the model they sit in:

| Model | Blocks |
|---|---|
| Flux / Chroma | TE, D00–D18 (double blocks), S00–S37 (single blocks) |
| Qwen-Image | TE, T00–T59 |
| Anima, Wan | TE, B00–… |
| Z-Image / Lumina 2 | TE, CR00–… / NR00–… (context / noise refiner), L00–… |

The editor groups them, with an **all** box per group, and offers presets: No
Text Encoder, Early / Middle / Late Blocks (by thirds), Skip Late Blocks, and for
Flux / Chroma Double Blocks Only and Single Blocks Only. For Flux / Chroma there are also Content
Only (S00–09), Style Only (S12–37), Without Content and Without Style, from
[SplitFlux](https://github.com/yangyt46/SplitFlux) (CVPR 2026), which found the
subject's content in the early single blocks and style in the later ones; like
B-LoRA's SDXL blocks they are strongest with LoRAs trained for them. The rest
are **experimental**: unlike SDXL there is no settled map yet of what each
transformer block does, so compare.

In the prompt a transformer LoRA is written with short `NAME*VALUE` entries
instead of 58 numbers; blocks not named stay at 1:

```
<lora:name:0.8:lbw=TE*0,S07-S20*0.5,D*0.8>     TE, a range, a whole group
<lora:name:1:lbw=EARLY*1,MIDDLE*0.5,LATE*0>    thirds of any model
```

`TE`/`BASE`, a block (`S07`), a range (`S07-S20`), a group (`D`, `S`, `IN`,
`OUT`) or `EARLY` / `MIDDLE` / `LATE` / `ALL`; this form works for SD 1.x and
SDXL too (`lbw=TE*0,OUT*0.5`). A preset name works as before.

Nunchaku (SVDQuant) models apply LoRAs their own way, so block weights have no
effect on them; GGUF and fp8 models work.

The **blocks** button always works. The editor says when block weights may not
act: a LoRA made for another kind of model (told from the key names in the
file), a Nunchaku model, or a model whose blocks were not recognised.

In the prompt an SD 1.x / SDXL block-weighted LoRA is written as
`<lora:name:0.8:lbw=1,0,0,0,0,0,0,1,0,0,0,0>`. Block weights are applied inside
the WebUI's own LoRA loader, so this also works when typed by hand, and a
preset name works there too (`lbw=No Text Encoder (−TE)`; names are matched without regard to case, and `-` works for `−` and `–`).

### Curve and your own presets

Under the presets a **curve** shows the block weights (the text encoder stays in
its cell). Drag a point to set it, or drag across the points to draw a curve;
steps of 0.05, hold Shift for 0.01. Hovering a preset draws it dashed over the
curve before you pick it.

**+ Save Preset** keeps the current block weights under a name of your own,
for the layout shown (one name can hold an SDXL and a Flux version, say). Your
presets show as dashed chips with a × to delete them, and work in the prompt
like the built-in ones (`lbw=My preset`). They are kept in `user_presets.json`
in the extension folder, which updates leave alone.

### Preset weights (curves)

Next to the presets, **Preset Weights…** offers SuperMerger's curve presets
(GRAD_V, GRAD_A, FLAT_25, WRAP08-16, MID12_50, OUT07, OUT12, RING…, SMOOTHSTEP
and its multiples, COSINE, CUBIC_HERMITE and their reverses). They are drawn
over the layout: exactly on SD 1.x, and SDXL's IN00-IN08 / OUT00-OUT08 spread
over the same curve by depth. A transformer has no UNet middle, so there the
curves that only rise or fall (SMOOTHSTEP, COSINE, FLAT, OUT07 / OUT12 and their
reverses) are listed first, as early → late, and run from the first block to
the last of each block group (Flux / Chroma: double blocks, then single blocks).
The V, A, ring and wrap shapes stay available as "UNet shapes", approximate on
transformers. IN07, IN12 and IN12_5, the mirror of OUT07 / OUT12 / OUT12_5
(input side on), are added to SuperMerger's set. The text encoder keeps its value. The values land in the cells,
so they can be edited afterwards.

## Merge & export

<img src="docs/merge-export.webp" width="640" alt="The Merge & export panel">

The merge button in the list's toolbar saves the LoRAs that are on as **one
LoRA file**, with the list's weights baked in: each LoRA's weight, its TE / UNet
weights and its block weights. Use the new file at weight 1 with no block
weights. With one LoRA on it resizes that LoRA (remake dimension).

| Method | What it does |
|---|---|
| **Exact** | Stacks the LoRAs' ranks per layer. The file gives the same result as the list (the panel reports the difference, normally below 0.001%). Its rank is the sum of the ranks, e.g. 64 + 64 = 128. |
| **SVD** | Exact stack, then reduced to a **rank**, or per layer to the share of its strength to **keep** (energy %). The SVD runs on the low-rank factors, so the LoRAs are never cross-mixed (summing up and down matrices separately, as some tools do with equal ranks, mixes them). |
| **TIES** | Per layer, each LoRA keeps its strongest changes (**density**), one sign wins per weight, and only what agrees is summed, then refactored to a LoRA by SVD. For LoRAs that fight each other. |
| **DARE** | Each LoRA drops changes at random (density) and is rescaled before the sum, optionally with TIES's sign vote. |

Output: a name, a subfolder of your LoRA folder, and fp16 / bf16 / fp32. **Use
it in the list** switches the merged LoRAs off and adds the new file at 1.

- Each layer keeps the first LoRA's key names. Names for the same weight from
  other trainers are recognised and merged into it: kohya and diffusers / PEFT
  names of an SD 1.x / SDXL UNet, and kohya and diffusers names of Flux / Chroma.
- Block weights are mapped the same way the generation applies them. Checked
  against the loader of ComfyUI / reForge on SDXL and Flux: an Exact merge
  equals the separate LoRAs to about 1e-7.
- LoHa, LoKr, DoRA and Tucker LoCon layers cannot be merged (they are not
  plain products). Exact copies such a layer if only one LoRA has it; the
  other methods stop and name it.
- The file records how it was made (`lora_mixer_merge` in its metadata).

**Metadata**, as SuperMerger offers it:

| Mode | The new file's metadata |
|---|---|
| **Create new** | Only what says what the LoRA is for (base model, network type), from the first LoRA. |
| **New, no output name** | The same, without `ss_output_name`. |
| **Merge** | The first LoRA's metadata, every LoRA's metadata kept whole (`sshs_cp0`, `sshs_cp1`, … with its weights in `sshs_ratio` / `sshs_blocks`), and the tag frequencies of all of them added together. |
| **Save all** | As Merge, without merging the tags. |
| **Use first LoRA** | The first LoRA's metadata as it is. |

In every mode the rank, alpha, precision, name and merge recipe describe the
new file, and hashes of the old files are dropped so the WebUI computes the new
file's own.

## Metadata

The tag button in the list's toolbar opens a **metadata editor** for any LoRA in
the list:

- **File**: rename the file; its preview, `.json` card and `.civitai.info` are
  renamed with it, and the list follows the new name.
- **In the file**: the safetensors header, with fields for name
  (`ss_output_name`), title, author, trigger words, tags, base model, license and
  description, and below them **every key** of the file to edit, rename, delete or
  add (training settings, `ss_tag_frequency`, the merge recipe…).
- **WebUI card**: the `.json` beside the file that the WebUI's card editor uses:
  activation text, preferred weight, negative text, SD version, description,
  notes.

Changing the header rewrites the file (the weights are copied as they are), so
the file gets a new hash and a lookup by hash (Civitai) no longer finds it. Tick
**Keep a backup** to keep the original as `.bak`. The card and the file name do
not touch the file itself. On Windows a LoRA the WebUI still holds open cannot be
rewritten; the editor says so.

## On and off mechanism

The accordion's checkbox decides where your LoRAs live.

- **On**: the mixer holds them. Any `<lora:...>` tag that shows up in the
  prompt moves into the list: pasted parameters, **Send to txt2img / img2img**,
  a click on a LoRA in the sidebar, or a tag you finish typing (taken when you
  leave the prompt box, never while you are typing in it). A LoRA already in the
  list takes the tag's weights and is switched on in its old place.
- **Off**: the prompt holds them. Switching the mixer off writes the rows that
  are on back into the prompt as ordinary tags (with split and block weights);
  rows that were off stay in the list. Pasted parameters and sidebar clicks
  stay as text, and the mixer never switches itself on.
- Switching it **on again** takes the tags back out of the prompt into the list,
  in the same order, with any weight you edited in the text meanwhile. A LoRA
  you deleted from the prompt is dropped from the list too.

`Settings > LoRA Mixer`: untick *move <lora> tags that appear in the prompt*
to stop the automatic pick-up while the mixer is on; switching it on or off
still moves the LoRAs.

Images made with the mixer carry `LoRA Mixer: N` in PNG info, the number of
tags it added.

## Files

```
scripts/lora_mixer.py      UI, prompt injection, /lora-mixer/* routes (list, blocks, convert, merge)
lib_loramixer/tags.py      building and reading <lora:...> tags
lib_loramixer/blocks.py    block layouts, presets, which block a weight belongs to
lib_loramixer/hook.py      block weights inside the WebUI's LoRA loader
lib_loramixer/catalog.py   the LoRA list, read through the WebUI's own LoRA page
lib_loramixer/merge.py     merging / resizing LoRA files (no WebUI imports)
lib_loramixer/export.py    Merge & export: mixer rows to merge inputs, saving
lib_loramixer/user_presets.py  block-weight presets you save (user_presets.json)
lib_loramixer/meta_edit.py     the metadata editor: header, WebUI card, renaming
javascript/lora_mixer.js   the list, picker, block editor and floating window
style.css
```

## Credits

- Idea and workflow from **Power Lora Loader** in
  [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) by rgthree. No code
  is shared; this is a separate implementation for the WebUI.
- Block weights follow the idea and the `lbw=` layouts of
  [LoRA Block Weight](https://github.com/hako-mikan/sd-webui-lora-block-weight)
  by hako-mikan. No code is shared.
- Merge methods follow [LoRA Power-Merger](https://github.com/larsupb/LoRA-Merger-ComfyUI)
  by larsupb and the TIES / DARE papers. No code is shared.
- Preset weight curves and metadata modes from
  [SuperMerger](https://github.com/hako-mikan/sd-webui-supermerger) by
  hako-mikan (the curve values of its `mbwpresets_master.txt`).
- Style / content blocks: *Implicit Style-Content Separation using B-LoRA*,
  Yarden Frenkel, Yael Vinker, Ariel Shamir, Daniel Cohen-Or (ECCV 2024).

Thanks also to **Claude**, for help building this
extension.

## License

MIT, see `LICENSE`.
