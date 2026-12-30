// LoRA Mixer: a list of LoRAs with on/off, weight, block weights, order and
// trigger words. State lives as JSON in the hidden textbox
// #lora_mixer_state_{tab}; the server turns enabled rows into <lora:...> tags
// at generation.

(function () {
    "use strict";

    const TABS = ["txt2img", "img2img"];
    const STEP = 0.05;
    const ICON = {
        add: '<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
        minus: '<svg viewBox="0 0 24 24"><path d="M5 12h14"/></svg>',
        plus: '<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
        remove: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
        grip: '<svg viewBox="0 0 24 24"><circle cx="9" cy="6" r="1.4"/><circle cx="15" cy="6" r="1.4"/><circle cx="9" cy="12" r="1.4"/><circle cx="15" cy="12" r="1.4"/><circle cx="9" cy="18" r="1.4"/><circle cx="15" cy="18" r="1.4"/></svg>',
        tag: '<svg viewBox="0 0 24 24"><path d="M20.6 13.4l-7.2 7.2a2 2 0 0 1-2.8 0L3 13V3h10l7.6 7.6a2 2 0 0 1 0 2.8z"/><circle cx="7.5" cy="7.5" r="1.5"/></svg>',
        refresh: '<svg viewBox="0 0 24 24"><path d="M21 12a9 9 0 1 1-2.6-6.4"/><path d="M21 3v6h-6"/></svg>',
        split: '<svg viewBox="0 0 24 24"><path d="M4 7h10M4 17h16M17 4v6M8 14v6"/></svg>',
        dock: '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 15h18"/></svg>',
        blocks: '<svg viewBox="0 0 24 24"><path d="M4 20V10M9 20V4M14 20v-8M19 20V7"/></svg>',
        grid: '<svg viewBox="0 0 24 24"><rect x="4" y="4" width="7" height="7" rx="1"/><rect x="13" y="4" width="7" height="7" rx="1"/><rect x="4" y="13" width="7" height="7" rx="1"/><rect x="13" y="13" width="7" height="7" rx="1"/></svg>',
        list: '<svg viewBox="0 0 24 24"><path d="M9 6h11M9 12h11M9 18h11"/><rect x="3.5" y="4.5" width="3" height="3" rx="0.5"/><rect x="3.5" y="10.5" width="3" height="3" rx="0.5"/><rect x="3.5" y="16.5" width="3" height="3" rx="0.5"/></svg>',
        all: '<svg viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="4"/><path d="M8 12l3 3 5-6"/></svg>',
        merge: '<svg viewBox="0 0 24 24"><path d="M6 3v6a6 6 0 0 0 6 6h0a6 6 0 0 1 6 6"/><path d="M18 3v6a6 6 0 0 1-6 6"/><path d="M12 15v6"/></svg>',
        close: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
        tag: '<svg viewBox="0 0 24 24"><path d="M3 12V4a1 1 0 0 1 1-1h8l9 9-9 9z"/><circle cx="7.5" cy="7.5" r="1.5"/></svg>',
    };

    let catalog = null;          // [{name, tag, folder, preview, weight, triggers, sd, hash}]
    let blockInfo = null;        // {family, layouts: {fam: [...]}, labels, groups, presets: [{name, about, values}], note}
    let catalogPromise = null;
    let catalogPartial = false;  // the server read the list while the WebUI was rescanning
    const stacks = {};           // tab -> Stack

    const app = () => (typeof gradioApp === "function" ? gradioApp() : document);
    const $ = (sel, root) => (root || app()).querySelector(sel);

    function el(tag, cls, html) {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (html !== undefined) e.innerHTML = html;
        return e;
    }

    function iconButton(icon, title, cls) {
        const b = el("button", "lrm-btn" + (cls ? " " + cls : ""), ICON[icon]);
        b.type = "button";
        b.title = title;
        b.setAttribute("aria-label", title);
        return b;
    }

    function fire(input) {
        if (typeof updateInput === "function") updateInput(input);
        else input.dispatchEvent(new Event("input", { bubbles: true }));
    }

    function round(v) {
        return Math.round(v * 1000) / 1000;
    }

    function loadBlockInfo() {
        return fetch("./lora-mixer/blocks")
            .then((r) => r.json())
            .then((d) => (blockInfo = Object.assign({ labels: {}, groups: {}, note: "" }, d)))
            .catch(() => (blockInfo = { family: "other", layouts: {}, labels: {}, groups: {}, presets: [], note: "" }));
    }

    function familyOf(values) {
        if (!values || !blockInfo) return null;
        for (const [fam, names] of Object.entries(blockInfo.layouts)) if (names.length === values.length) return fam;
        return null;
    }

    function presetFor(values) {
        if (!values || !blockInfo) return null;
        const fam = familyOf(values);
        const p = blockInfo.presets.find((x) => x.values[fam] && x.values[fam].every((v, i) => Math.abs(v - values[i]) < 1e-9));
        return p ? p.name : null;
    }

    // A hint shown inside the block editor when block weights may have no effect.
    // It never stops you from editing them.
    function blocksHint(info, fam) {
        if (!blockInfo) return "";
        if (blockInfo.note) return blockInfo.note;
        const modelFam = blockInfo.family;
        if (!blockInfo.layouts || !blockInfo.layouts[modelFam]) {
            return "The loaded model's blocks were not recognised, so the LoRA is used without block weights.";
        }
        const sdModel = modelFam === "sdxl" || modelFam === "sd1";
        if (info && info.arch === "dit" && sdModel) {
            return "This LoRA is for a transformer model (Flux, Qwen, Anima…), not for the selected SD 1.x / SDXL model. The values are kept and apply once you select a model of that layout.";
        }
        if (info && info.arch === "sd" && !sdModel) {
            return "This LoRA looks like one for SD 1.x / SDXL, not for the selected model.";
        }
        if (fam !== modelFam) {
            return `Editing the ${labelOf(fam)} layout; the selected model is ${labelOf(modelFam)}, so these values will not apply to it.`;
        }
        if (!sdModel) {
            return "Transformer block weights are experimental: there is no settled map of what each block does yet. Try the presets and compare.";
        }
        return "";
    }

    function labelOf(fam) {
        return (blockInfo && blockInfo.labels && blockInfo.labels[fam]) || ({ sdxl: "SDXL", sd1: "SD 1.x" }[fam]) || fam;
    }

    function prefixOf(name) {
        return name === "BASE" ? "BASE" : name.replace(/\d+$/, "");
    }

    // The loaded model can change at any time (checkpoint dropdown); follow it.
    function watchFamily() {
        setInterval(() => {
            if (document.hidden || !blockInfo) return;
            fetch("./lora-mixer/family").then((r) => r.json()).then((d) => {
                if (d && d.family && d.family !== blockInfo.family) {
                    // A new model may bring a new layout (Flux, Anima…): fetch them again.
                    loadBlockInfo().then(() => Object.values(stacks).forEach((s) => s.render()));
                }
            }).catch(() => {});
        }, 4000);
    }

    // Curve presets of SuperMerger's "Preset Weights" (mbwpresets_master.txt), plus
    // IN07 / IN12 / IN12_5, the mirror of its OUT ones. Its 25
    // UNet values (IN00-IN11, M00, OUT00-OUT11); its BASE value is left out. They are
    // drawn over any layout by relative depth: SD 1.x exactly, SDXL's IN00-IN08 /
    // OUT00-OUT08 spread over the same curve, a transformer's blocks in order from
    // the first (IN00) through the middle (M00) to the last (OUT11).
    const CURVES = [
        ["GRAD_V", [1,0.9167,0.8333,0.75,0.6667,0.5833,0.5,0.4167,0.3333,0.25,0.1667,0.0833,0,0.0833,0.1667,0.25,0.3333,0.4167,0.5,0.5833,0.6667,0.75,0.8333,0.9167,1]],
        ["GRAD_A", [0,0.0833,0.1667,0.25,0.3333,0.4167,0.5,0.5833,0.6667,0.75,0.8333,0.9167,1,0.9167,0.8333,0.75,0.6667,0.5833,0.5,0.4167,0.3333,0.25,0.1667,0.0833,0]],
        ["FLAT_25", [0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25]],
        ["FLAT_75", [0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75,0.75]],
        ["WRAP08", [1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1]],
        ["WRAP12", [1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1]],
        ["WRAP14", [1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1]],
        ["WRAP16", [1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1]],
        ["MID12_50", [0,0,0,0,0,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0,0,0,0,0,0]],
        ["IN07", [1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]],
        ["IN12", [1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0]],
        ["IN12_5", [1,1,1,1,1,1,1,1,1,1,1,1,0.5,0,0,0,0,0,0,0,0,0,0,0,0]],
        ["OUT07", [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1]],
        ["OUT12", [0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1]],
        ["OUT12_5", [0,0,0,0,0,0,0,0,0,0,0,0,0.5,1,1,1,1,1,1,1,1,1,1,1,1]],
        ["RING08_SOFT", [0,0,0,0,0,0.5,1,1,1,0.5,0,0,0,0,0,0.5,1,1,1,0.5,0,0,0,0,0]],
        ["RING08_5", [0,0,0,0,0,0,1,1,1,1,0,0,0,0,0,1,1,1,1,0,0,0,0,0,0]],
        ["RING10_5", [0,0,0,0,0,1,1,1,1,1,0,0,0,0,0,1,1,1,1,1,0,0,0,0,0]],
        ["RING10_3", [0,0,0,0,0,0,1,1,1,1,1,0,0,0,1,1,1,1,1,0,0,0,0,0,0]],
        ["SMOOTHSTEP", [0,0.0051,0.0197,0.043,0.0741,0.1121,0.1562,0.2056,0.2593,0.3164,0.3762,0.4376,0.5,0.5624,0.6238,0.6836,0.7407,0.7944,0.8438,0.8879,0.9259,0.957,0.9803,0.9949,1]],
        ["REVERSE-SMOOTHSTEP", [1,0.9949,0.9803,0.957,0.9259,0.8879,0.8438,0.7944,0.7407,0.6836,0.6238,0.5624,0.5,0.4376,0.3762,0.3164,0.2593,0.2056,0.1562,0.1121,0.0741,0.043,0.0197,0.0051,0]],
        ["SMOOTHSTEP*2", [0,0.0101,0.0394,0.0859,0.1481,0.2242,0.3125,0.4112,0.5185,0.6328,0.7523,0.8753,1,0.8753,0.7523,0.6328,0.5185,0.4112,0.3125,0.2242,0.1481,0.0859,0.0394,0.0101,0]],
        ["R_SMOOTHSTEP*2", [1,0.9899,0.9606,0.9141,0.8519,0.7758,0.6875,0.5888,0.4815,0.3672,0.2477,0.1247,0,0.1247,0.2477,0.3672,0.4815,0.5888,0.6875,0.7758,0.8519,0.9141,0.9606,0.9899,1]],
        ["SMOOTHSTEP*3", [0,0.0152,0.059,0.1289,0.2222,0.3364,0.4688,0.6168,0.7778,0.9492,0.8715,0.6871,0.5,0.3129,0.1285,0.0508,0.2222,0.3832,0.5312,0.6636,0.7778,0.8711,0.941,0.9848,1]],
        ["R_SMOOTHSTEP*3", [1,0.9848,0.941,0.8711,0.7778,0.6636,0.5312,0.3832,0.2222,0.0508,0.1285,0.3129,0.5,0.6871,0.8715,0.9492,0.7778,0.6168,0.4688,0.3364,0.2222,0.1289,0.059,0.0152,0]],
        ["SMOOTHSTEP*4", [0,0.0203,0.0787,0.1719,0.2963,0.4485,0.625,0.8223,0.963,0.7344,0.4954,0.2494,0,0.2494,0.4954,0.7344,0.963,0.8223,0.625,0.4485,0.2963,0.1719,0.0787,0.0203,0]],
        ["R_SMOOTHSTEP*4", [1,0.9797,0.9213,0.8281,0.7037,0.5515,0.375,0.1777,0.037,0.2656,0.5046,0.7506,1,0.7506,0.5046,0.2656,0.037,0.1777,0.375,0.5515,0.7037,0.8281,0.9213,0.9797,1]],
        ["SMOOTHSTEP/2", [0,0.0197,0.0741,0.1562,0.2593,0.3762,0.5,0.6238,0.7407,0.8438,0.9259,0.9803,1,0.9803,0.9259,0.8438,0.7407,0.6238,0.5,0.3762,0.2593,0.1562,0.0741,0.0197,0]],
        ["R_SMOOTHSTEP/2", [1,0.9803,0.9259,0.8438,0.7407,0.6238,0.5,0.3762,0.2593,0.1562,0.0741,0.0197,0,0.0197,0.0741,0.1562,0.2593,0.3762,0.5,0.6238,0.7407,0.8438,0.9259,0.9803,1]],
        ["SMOOTHSTEP/3", [0,0.043,0.1562,0.3164,0.5,0.6836,0.8438,0.957,1,0.957,0.8438,0.6836,0.5,0.3164,0.1562,0.043,0,0.043,0.1562,0.3164,0.5,0.6836,0.8438,0.957,1]],
        ["R_SMOOTHSTEP/3", [1,0.957,0.8438,0.6836,0.5,0.3164,0.1562,0.043,0,0.043,0.1562,0.3164,0.5,0.6836,0.8438,0.957,1,0.957,0.8438,0.6836,0.5,0.3164,0.1562,0.043,0]],
        ["SMOOTHSTEP/4", [0,0.0741,0.2593,0.5,0.7407,0.9259,1,0.9259,0.7407,0.5,0.2593,0.0741,0,0.0741,0.2593,0.5,0.7407,0.9259,1,0.9259,0.7407,0.5,0.2593,0.0741,0]],
        ["R_SMOOTHSTEP/4", [1,0.9259,0.7407,0.5,0.2593,0.0741,0,0.0741,0.2593,0.5,0.7407,0.9259,1,0.9259,0.7407,0.5,0.2593,0.0741,0,0.0741,0.2593,0.5,0.7407,0.9259,1]],
        ["COSINE", [1,0.9957,0.983,0.9619,0.933,0.8967,0.8536,0.8044,0.75,0.6913,0.6294,0.5653,0.5,0.4347,0.3706,0.3087,0.25,0.1956,0.1464,0.1033,0.067,0.0381,0.017,0.0043,0]],
        ["REVERSE_COSINE", [0,0.0043,0.017,0.0381,0.067,0.1033,0.1464,0.1956,0.25,0.3087,0.3706,0.4347,0.5,0.5653,0.6294,0.6913,0.75,0.8044,0.8536,0.8967,0.933,0.9619,0.983,0.9957,1]],
        ["TRUE_CUBIC_HERMITE", [0,0.199,0.3258,0.4246,0.4985,0.55,0.582,0.5974,0.5988,0.589,0.5709,0.5473,0.5208,0.4944,0.4707,0.4526,0.4429,0.4443,0.4596,0.4917,0.5432,0.617,0.7159,0.8426,1]],
        ["TRUE_REVERSE_CUBIC_HERMITE", [1,0.801,0.6742,0.5754,0.5015,0.45,0.418,0.4026,0.4012,0.411,0.4291,0.4527,0.4792,0.5056,0.5293,0.5474,0.5571,0.5557,0.5404,0.5083,0.4568,0.383,0.2841,0.1574,0]],
        ["FAKE_CUBIC_HERMITE", [0,0.1576,0.2849,0.3848,0.4599,0.513,0.5469,0.5643,0.5679,0.5605,0.5449,0.5238,0.5,0.4762,0.4551,0.4395,0.4321,0.4357,0.4531,0.487,0.5401,0.6152,0.7151,0.8424,1]],
        ["FAKE_REVERSE_CUBIC_HERMITE", [1,0.8424,0.7151,0.6152,0.5401,0.487,0.4531,0.4357,0.4321,0.4395,0.4551,0.4762,0.5,0.5238,0.5449,0.5605,0.5679,0.5643,0.5469,0.513,0.4599,0.3848,0.2849,0.1576,0]],
    ];

    const round2 = (v) => Math.round(v * 100) / 100;     // fits the small cells of 58-block layouts

    function curveAt(points, t) {            // points evenly spaced over 0..1
        const x = Math.max(0, Math.min(1, t)) * (points.length - 1);
        const i = Math.min(points.length - 2, Math.floor(x));
        return points[i] + (points[i + 1] - points[i]) * (x - i);
    }

    // The values of a curve preset for a layout; the text encoder (BASE) keeps its value.
    function curveValues(curve, names, fam, current) {
        const ins = curve.slice(0, 12), mid = curve[12], outs = curve.slice(13);
        const sd = names.every((n) => /^(BASE|IN\d+|M00|OUT\d+)$/.test(n));
        if (sd) {
            const deep = fam === "sdxl" ? 8 : 11;     // highest IN / OUT index of the full UNet
            return names.map((n, i) => {
                if (n === "BASE") return current[i];
                if (n === "M00") return round(mid);
                const k = parseInt(n.replace(/\D+/g, ""), 10) / deep;
                return round(curveAt(n.startsWith("IN") ? ins : outs, k));
            });
        }
        // A transformer: each group of blocks (Flux's double, then single blocks) runs
        // the whole curve on its own, first block to last.
        const out = current.slice();
        const groups = new Map();
        names.forEach((n, i) => {
            if (n === "BASE") return;
            const g = n.replace(/\d+$/, "");
            if (!groups.has(g)) groups.set(g, []);
            groups.get(g).push(i);
        });
        for (const idx of groups.values()) {
            idx.forEach((i, k) => (out[i] = round2(curveAt(curve, idx.length > 1 ? k / (idx.length - 1) : 0.5))));
        }
        return out;
    }

    // Curves that only rise or only fall: "early vs late blocks", which keeps its
    // meaning on a transformer. The others are shaped by the UNet's middle.
    function isMonotonic(curve) {
        let up = true, down = true;
        for (let i = 1; i < curve.length; i++) {
            if (curve[i] < curve[i - 1] - 1e-9) up = false;
            if (curve[i] > curve[i - 1] + 1e-9) down = false;
        }
        return up || down;
    }

    // A curve of the block weights (Detail Daemon style). Drag a point, or drag
    // across the points to draw a curve; hovering a preset shows it dashed.
    // The text encoder (BASE) is left to its cell.
    function weightGraph(names, vals, commit) {
        const W = 1000, H = 160, L = 4, R = 4, T = 12, B = 12;
        const idx = names.map((_n, i) => i).filter((i) => names[i] !== "BASE");
        const node = el("div", "lrm-graph");
        const NS = "http://www.w3.org/2000/svg";
        const svg = document.createElementNS(NS, "svg");
        svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
        svg.setAttribute("preserveAspectRatio", "none");
        const axis = el("div", "lrm-graph-axis");
        const labels = el("div", "lrm-graph-labels");
        const readout = el("div", "lrm-graph-readout");
        node.append(axis, svg, labels, readout);
        let live = vals.slice();
        let ghostVals = null;
        let lo = 0, hi = 1;
        let drag = null;
        const range = () => {
            if (drag) { lo = drag.lo; hi = drag.hi; return; }
            const all = idx.map((i) => live[i]).concat(ghostVals ? idx.map((i) => ghostVals[i]) : []);
            lo = Math.min(0, ...all);
            hi = Math.max(1.2, ...all);
        };
        const x = (k) => L + (idx.length > 1 ? k / (idx.length - 1) : 0.5) * (W - L - R);
        const y = (v) => T + (hi - v) / (hi - lo) * (H - T - B);
        const path = (v) => idx.map((i, k) => `${k && !cuts.includes(k) ? "L" : "M"}${x(k).toFixed(1)} ${y(v[i]).toFixed(1)}`).join(" ");
        const mk = (tag, attrs) => {
            const e = document.createElementNS(NS, tag);
            for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
            return e;
        };
        // where the block groups change: IN | MID | OUT, double | single...
        const groupOf = (n) => (n === "M00" ? "M" : n.replace(/\d+$/, ""));
        const cuts = [];
        idx.forEach((i, k) => { if (k && groupOf(names[i]) !== groupOf(names[idx[k - 1]])) cuts.push(k); });
        const draw = () => {
            range();
            svg.textContent = "";
            for (const v of [0, 1]) {
                if (v < lo || v > hi) continue;
                svg.append(mk("line", { x1: 0, x2: W, y1: y(v), y2: y(v), class: v ? "lrm-graph-one" : "lrm-graph-zero", "vector-effect": "non-scaling-stroke" }));
            }
            for (const k of cuts) {
                const cx = (x(k - 1) + x(k)) / 2;
                svg.append(mk("line", { x1: cx, x2: cx, y1: 0, y2: H, class: "lrm-graph-cut", "vector-effect": "non-scaling-stroke" }));
            }
            if (ghostVals) svg.append(mk("path", { d: path(ghostVals), class: "lrm-graph-ghost", "vector-effect": "non-scaling-stroke" }));
            svg.append(mk("path", { d: path(live), class: "lrm-graph-line", "vector-effect": "non-scaling-stroke" }));
            idx.forEach((i, k) => svg.append(mk("path", {
                d: `M${x(k).toFixed(1)} ${y(live[i]).toFixed(1)}h0`, class: "lrm-graph-dot" + (Math.abs(live[i] - 1) > 1e-9 ? " lrm-graph-dot-changed" : ""),
                "vector-effect": "non-scaling-stroke",
            })));
            axis.innerHTML = `<span style="top:${(y(hi) / H * 100).toFixed(1)}%">${round(hi)}</span>` +
                (hi > 1.1 ? `<span style="top:${(y(1) / H * 100).toFixed(1)}%">1</span>` : "") +
                (lo < 0 && hi > 0 ? `<span style="top:${(y(0) / H * 100).toFixed(1)}%">0</span>` : "") +
                `<span style="top:${(y(lo) / H * 100).toFixed(1)}%">${round(lo)}</span>`;
        };
        // group names under the curve
        const starts = [0].concat(cuts);
        starts.forEach((k0, gi) => {
            const k1 = (starts[gi + 1] || idx.length) - 1;
            const n = names[idx[k0]];
            const g = groupOf(n);
            const span = el("span", "", escapeHtml(g === "M" ? "MID" : k0 === k1 ? n : `${n}–${names[idx[k1]].replace(/^\D+/, "")}`));
            span.style.left = (((x(k0) + x(k1)) / 2) / W * 100).toFixed(2) + "%";
            labels.append(span);
        });
        const at = (e) => {
            const r = svg.getBoundingClientRect();
            const px = (e.clientX - r.left) / r.width * W, py = (e.clientY - r.top) / r.height * H;
            let k = Math.round((px - L) / (W - L - R) * (idx.length - 1));
            k = Math.max(0, Math.min(idx.length - 1, k));
            const v = hi - (py - T) / (H - T - B) * (hi - lo);
            return { k, v };
        };
        const show = (k) => { readout.textContent = `${names[idx[k]]}  ${live[idx[k]]}`; };
        svg.addEventListener("pointerdown", (e) => {
            if (e.button !== 0) return;
            e.preventDefault();
            svg.setPointerCapture(e.pointerId);
            drag = { lo, hi };
            move(e);
        });
        const move = (e) => {
            const { k, v } = at(e);
            if (drag) {
                // the scale stays put while dragging; snap to 0.05
                const step = e.shiftKey ? 0.01 : 0.05;
                live[idx[k]] = round(Math.max(drag.lo, Math.min(drag.hi, Math.round(v / step) * step)));
                draw();
            }
            show(k);
        };
        svg.addEventListener("pointermove", move);
        const end = () => {
            if (!drag) return;
            drag = null;
            if (live.some((v, i) => Math.abs(v - vals[i]) > 1e-9)) commit(live.slice());
        };
        svg.addEventListener("pointerup", end);
        svg.addEventListener("pointercancel", end);
        svg.addEventListener("pointerleave", () => { if (!drag) readout.textContent = ""; });
        node.title = "Drag a point, or drag across the points to draw a curve. Steps of 0.05; hold Shift for 0.01.";
        draw();
        return {
            node,
            ghost(v) {
                ghostVals = v && v.length === names.length ? v : null;
                draw();
            },
        };
    }

    function isNeutral(values) {
        return !values || values.every((v) => Math.abs(v - 1) < 1e-9);
    }

    // Search text: lower case, with _ - . read as spaces ("stone sauna" finds
    // Stone_Sauna-v2). Same length as the input, so match positions line up.
    function norm(s) {
        return String(s || "").toLowerCase().replace(/[_\-.]/g, " ");
    }

    let byTag = new Map();
    let byName = new Map();

    function indexCatalog(items) {
        byTag = new Map();
        byName = new Map();
        items.forEach((c, i) => {
            c._i = i;
            c._tag = String(c.tag).toLowerCase();
            c._n = norm(c.name);
            c._folder = String(c.folder || "").toLowerCase();
            c._hay = [c._n, norm(c.tag), norm(c.folder), norm((c.triggers || []).join(" "))].join("\n");
            if (!byTag.has(c._tag)) byTag.set(c._tag, c);
            const n = String(c.name).toLowerCase();
            if (!byName.has(n)) byName.set(n, c);
        });
        items.slice().sort((a, b) => a._n.localeCompare(b._n)).forEach((c, i) => (c._byName = i));
        return items;
    }

    function loadCatalog(refresh) {
        // An empty list is never kept: the WebUI may have been rescanning its folders.
        // An empty or partial list is never kept: the WebUI may have been rescanning its folders.
        const stale = catalog && (!catalog.length || catalogPartial);
        if (catalog && !stale && !refresh) return Promise.resolve(catalog);
        if (catalogPromise && !refresh && !stale) return catalogPromise;
        catalogPromise = fetch("./lora-mixer/list" + (refresh ? "?refresh=true" : ""))
            .then((r) => r.json())
            .then((d) => {
                catalog = indexCatalog(d.items || []);
                catalogPartial = d.complete === false;
                return catalog;
            })
            .catch(() => (catalog = indexCatalog([])));
        return catalogPromise;
    }

    function findLora(tag) {
        if (!catalog) return null;
        const t = String(tag).toLowerCase();
        return byTag.get(t) || byName.get(t) || null;
    }

    // ------------------------------------------------- picker preferences

    function loadJSON(key, fallback) {
        try { const v = JSON.parse(localStorage.getItem(key) || "null"); return v ?? fallback; } catch (e) { return fallback; }
    }

    function saveJSON(key, value) {
        try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* storage unavailable */ }
    }

    const PREFS_KEY = "lora-mixer-picker";
    const FAVS_KEY = "lora-mixer-favorites";
    const RECENT_KEY = "lora-mixer-recent";
    const RECENT_MAX = 60;
    // Sort and view are remembered; the folder and All / ★ / Recent only for this
    // page, so a filter picked once does not hide most LoRAs after a reload.
    const saved = loadJSON(PREFS_KEY, {});
    const prefs = { folder: "", scope: "all", sort: saved.sort || "folder", view: saved.view || "list" };
    const favorites = new Set(loadJSON(FAVS_KEY, []));
    let recent = loadJSON(RECENT_KEY, []);

    function toggleFavorite(tag) {
        if (favorites.has(tag)) favorites.delete(tag);
        else favorites.add(tag);
        saveJSON(FAVS_KEY, [...favorites]);
    }

    function noteRecent(tag) {
        recent = [tag, ...recent.filter((t) => t !== tag)].slice(0, RECENT_MAX);
        saveJSON(RECENT_KEY, recent);
    }

    // How well a LoRA matches the search words, or -1. Every word must appear
    // somewhere (name, tag, folder, trigger words); hits in the name rank first.
    function score(c, words, whole) {
        let s = 0;
        for (const w of words) {
            if (!c._hay.includes(w)) return -1;
            const i = c._n.indexOf(w);
            if (i === 0) s += 30;
            else if (i > 0) s += c._n[i - 1] === " " ? 20 : 10;
            else if (c._folder.includes(w)) s += 3;
            else s += 1;
        }
        if (c._n === whole) s += 100;
        return s;
    }

    function highlight(name, n, words) {
        if (!words.length || n.length !== name.length) return escapeHtml(name);
        const marks = new Array(name.length).fill(false);
        for (const w of words) {
            const i = n.indexOf(w);
            if (i >= 0) for (let k = i; k < i + w.length; k++) marks[k] = true;
        }
        let out = "";
        let open = false;
        for (let k = 0; k < name.length; k++) {
            if (marks[k] !== open) { out += marks[k] ? "<mark>" : "</mark>"; open = marks[k]; }
            out += escapeHtml(name[k]);
        }
        return out + (open ? "</mark>" : "");
    }

    // ------------------------------------------------------------- picker

    const ROW_H = 48;            // list view row height, px (matches style.css)
    const TILE_W = 124;          // grid view: smallest tile width
    const TILE_H = 168;          // grid view: tile height

    // Only the rows in view are in the page, so thousands of LoRAs scroll
    // smoothly and only the visible thumbnails are loaded.
    class Picker {
        constructor(stack) {
            this.stack = stack;
            this.node = el("div", "lrm-picker");
            this.node.hidden = true;
            this.hits = [];
            this.words = [];
            this.used = new Set();
            this.active = 0;
            this.cols = 1;
            this.rowH = ROW_H;
            this.painted = "";
            this.onPick = null;
            this.multi = false;

            this.search = el("input", "lrm-search");
            this.search.type = "search";
            this.search.placeholder = "Search name, folder, trigger word…";
            this.viewBtn = iconButton(prefs.view === "grid" ? "list" : "grid", "Grid / list view", "lrm-view");
            this.viewBtn.addEventListener("click", () => {
                prefs.view = prefs.view === "grid" ? "list" : "grid";
                saveJSON(PREFS_KEY, { sort: prefs.sort, view: prefs.view });
                this.viewBtn.innerHTML = ICON[prefs.view === "grid" ? "list" : "grid"];
                this.painted = "";
                this.list.scrollTop = 0;
                this.paint();
                this.search.focus();
            });
            const refresh = iconButton("refresh", "Rescan the LoRA folders");
            refresh.addEventListener("click", () => {
                this.status.textContent = "Scanning…";
                loadCatalog(true).then(() => { this.fillFolders(); this.filter(); this.stack.render(); });
            });
            const top = el("div", "lrm-picker-top");
            top.append(this.search, this.viewBtn, refresh);

            const filters = el("div", "lrm-picker-filters");
            this.scope = el("span", "lrm-seg");
            for (const [id, label, title] of [["all", "All", "Every LoRA"], ["fav", "★", "Favorites (click ☆ on a LoRA)"], ["recent", "Recent", "Recently added"]]) {
                const b = el("button", "lrm-seg-btn", label);
                b.type = "button";
                b.title = title;
                b.dataset.scope = id;
                b.addEventListener("click", () => {
                    prefs.scope = id;
                    saveJSON(PREFS_KEY, { sort: prefs.sort, view: prefs.view });
                    this.filter();
                    this.search.focus();
                });
                this.scope.append(b);
            }
            this.folderSel = el("select", "lrm-select lrm-folder");
            this.folderSel.title = "Folder";
            this.folderSel.addEventListener("change", () => {
                prefs.folder = this.folderSel.value;
                saveJSON(PREFS_KEY, { sort: prefs.sort, view: prefs.view });
                this.filter();
            });
            this.sortSel = el("select", "lrm-select lrm-sort");
            this.sortSel.title = "Order (search results put the best matches first)";
            for (const [v, label] of [["folder", "Folder"], ["name", "Name"], ["newest", "Newest"]]) {
                const o = el("option", "", label);
                o.value = v;
                this.sortSel.append(o);
            }
            this.sortSel.value = prefs.sort;
            this.sortSel.addEventListener("change", () => {
                prefs.sort = this.sortSel.value;
                saveJSON(PREFS_KEY, { sort: prefs.sort, view: prefs.view });
                this.filter();
            });
            filters.append(this.scope, this.folderSel, this.sortSel);

            this.list = el("div", "lrm-picker-list");
            this.spacer = el("div", "lrm-picker-spacer");
            this.win = el("div", "lrm-picker-window");
            this.spacer.append(this.win);
            this.list.append(this.spacer);
            this.status = el("div", "lrm-picker-status");
            this.node.append(top, filters, this.list, this.status);

            this.search.addEventListener("input", () => {
                clearTimeout(this.timer);
                this.timer = setTimeout(() => this.filter(), 60);
            });
            this.node.addEventListener("keydown", (e) => this.key(e));
            this.list.addEventListener("scroll", () => {
                if (this.frame) return;
                this.frame = requestAnimationFrame(() => { this.frame = null; this.paint(); });
            });
            this.win.addEventListener("click", (e) => {
                const row = e.target.closest(".lrm-pick");
                if (!row) return;
                const c = this.hits[Number(row.dataset.i)];
                if (e.target.closest(".lrm-star")) {
                    toggleFavorite(c._tag);
                    if (prefs.scope === "fav") this.filter(true);
                    else this.paint(true);
                    return;
                }
                this.pick(c, e.shiftKey || e.ctrlKey || e.metaKey);
            });
            this.win.addEventListener("mousemove", (e) => {
                const row = e.target.closest(".lrm-pick");
                if (row) this.setActive(Number(row.dataset.i), false);
            });
            new ResizeObserver(() => { if (!this.node.hidden) this.paint(); }).observe(this.list);
            document.addEventListener("mousedown", (e) => {
                if (!this.node.hidden && !this.node.contains(e.target) && !e.target.closest(".lrm-open-picker")) this.close();
            });
        }

        // multi: Shift/Ctrl+click or Shift+Enter adds and keeps the picker open.
        open(onPick, multi) {
            this.onPick = onPick;
            this.multi = !!multi;
            this.node.hidden = false;
            this.search.value = "";
            this.status.textContent = "Loading…";
            loadCatalog().then(() => { this.fillFolders(); this.filter(); });
            setTimeout(() => this.search.focus(), 0);
        }

        close() {
            this.node.hidden = true;
            this.onPick = null;
        }

        fillFolders() {
            if (this.foldersOf === catalog) return;
            this.foldersOf = catalog;
            const counts = new Map();
            let top = 0;
            for (const c of catalog) {
                if (!c.folder) { top++; continue; }
                const parts = String(c.folder).split("/");
                for (let k = 1; k <= parts.length; k++) {
                    const p = parts.slice(0, k).join("/");
                    counts.set(p, (counts.get(p) || 0) + 1);
                }
            }
            this.folderSel.innerHTML = "";
            const add = (value, label) => {
                const o = el("option");
                o.value = value;
                o.textContent = label;
                this.folderSel.append(o);
            };
            add("", `All folders (${catalog.length})`);
            if (top && counts.size) add("/", `(top level) (${top})`);
            [...counts.keys()].sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase())).forEach((p) => {
                const parts = p.split("/");
                add(p.toLowerCase(), "   ".repeat(parts.length - 1) + parts[parts.length - 1] + ` (${counts.get(p)})`);
            });
            if (![...this.folderSel.options].some((o) => o.value === prefs.folder)) prefs.folder = "";
            this.folderSel.value = prefs.folder;
        }

        filter(keepPlace) {
            if (!catalog) return;
            for (const b of this.scope.children) b.classList.toggle("lrm-active", b.dataset.scope === prefs.scope);
            const q = norm(this.search.value.trim());
            const words = q.split(/\s+/).filter(Boolean);
            const whole = words.join(" ");
            this.words = words;
            this.used = new Set(this.stack.items.map((i) => i.name.toLowerCase()));

            let pool = catalog;
            if (prefs.scope === "fav") pool = catalog.filter((c) => favorites.has(c._tag));
            else if (prefs.scope === "recent") pool = recent.map((t) => byTag.get(t)).filter(Boolean);
            const f = prefs.folder;
            if (f === "/") pool = pool.filter((c) => !c._folder);
            else if (f) pool = pool.filter((c) => c._folder === f || c._folder.startsWith(f + "/"));

            const base = prefs.scope === "recent" ? null
                : prefs.sort === "name" ? (a, b) => a._byName - b._byName
                    : prefs.sort === "newest" ? (a, b) => (b.mt || 0) - (a.mt || 0) || a._i - b._i
                        : (a, b) => a._i - b._i;
            let hits;
            if (words.length) {
                const scored = [];
                for (const c of pool) {
                    const s = score(c, words, whole);
                    if (s >= 0) scored.push([s, c]);
                }
                scored.sort((a, b) => b[0] - a[0] || (base ? base(a[1], b[1]) : 0));
                hits = scored.map((x) => x[1]);
            } else {
                hits = base ? pool.slice().sort(base) : pool.slice();
            }
            this.hits = hits;
            if (!keepPlace) {
                this.active = 0;
                this.list.scrollTop = 0;
            }
            this.active = Math.min(this.active, Math.max(hits.length - 1, 0));
            this.status.textContent = `${hits.length} of ${catalog.length}` +
                (this.multi ? "  ·  ↑↓ Enter  ·  Shift+Enter / Shift+click: add and keep open" : "  ·  ↑↓ Enter");
            this.paint(true);
        }

        paint(force) {
            const grid = prefs.view === "grid";
            const n = this.hits.length;
            const width = this.list.clientWidth || 300;
            this.cols = grid ? Math.max(1, Math.floor((width - 8) / TILE_W)) : 1;
            this.rowH = grid ? TILE_H : ROW_H;
            const rows = Math.ceil(n / this.cols);
            this.spacer.style.height = rows * this.rowH + "px";
            this.win.classList.toggle("lrm-grid-view", grid);
            this.win.style.gridTemplateColumns = grid ? `repeat(${this.cols}, minmax(0, 1fr))` : "";
            if (!n) {
                this.painted = "";
                this.win.style.transform = "";
                this.win.innerHTML = `<div class="lrm-empty">${!catalog ? "Loading…"
                    : !catalog.length ? "No LoRAs found."
                        : prefs.scope === "fav" && !favorites.size ? "No favorites yet: click ☆ on a LoRA."
                            : prefs.scope === "recent" && !recent.length ? "Nothing added yet."
                                : "No match."}</div>`;
                return;
            }
            const h = this.list.clientHeight || 400;
            const first = Math.max(0, Math.floor(this.list.scrollTop / this.rowH) - 2);
            const last = Math.min(rows, Math.ceil((this.list.scrollTop + h) / this.rowH) + 2);
            const key = [first, last, this.cols, grid].join();
            if (!force && key === this.painted) return;
            this.painted = key;
            this.win.style.transform = `translateY(${first * this.rowH}px)`;
            let html = "";
            for (let i = first * this.cols; i < Math.min(n, last * this.cols); i++) {
                const c = this.hits[i];
                const cls = "lrm-pick" + (this.used.has(c._tag) ? " lrm-used" : "") + (i === this.active ? " lrm-active" : "");
                const sub = [c.folder, c.sd].filter(Boolean).join("  ·  ");
                const fav = favorites.has(c._tag);
                html += `<div class="${cls}" data-i="${i}" title="${escapeHtml(c.tag + (c.hash ? "  ·  " + c.hash : "") + (c.folder ? "\n" + c.folder : ""))}">` +
                    `<span class="lrm-thumb">${c.preview ? `<img loading="lazy" decoding="async" src="${escapeHtml(c.preview)}" alt="">` : ""}</span>` +
                    `<span class="lrm-pick-text"><span class="lrm-pick-name">${highlight(c.name, c._n, this.words)}</span>` +
                    (sub ? `<span class="lrm-pick-sub">${escapeHtml(sub)}</span>` : "") + "</span>" +
                    `<span class="lrm-star${fav ? " lrm-fav" : ""}" title="${fav ? "Remove from favorites" : "Add to favorites"}">${fav ? "★" : "☆"}</span></div>`;
            }
            this.win.innerHTML = html;
        }

        setActive(i, scroll) {
            const n = this.hits.length;
            if (!n) return;
            i = Math.max(0, Math.min(n - 1, i));
            if (i !== this.active) {
                const old = this.win.querySelector(`.lrm-pick[data-i="${this.active}"]`);
                if (old) old.classList.remove("lrm-active");
                this.active = i;
                const now = this.win.querySelector(`.lrm-pick[data-i="${i}"]`);
                if (now) now.classList.add("lrm-active");
            }
            if (!scroll) return;
            const y = Math.floor(i / this.cols) * this.rowH;
            if (y < this.list.scrollTop) this.list.scrollTop = y;
            else if (y + this.rowH > this.list.scrollTop + this.list.clientHeight) this.list.scrollTop = y + this.rowH - this.list.clientHeight;
            this.paint(true);
        }

        key(e) {
            const page = Math.max(1, Math.floor(this.list.clientHeight / this.rowH)) * this.cols;
            const moves = { ArrowDown: this.cols, ArrowUp: -this.cols, PageDown: page, PageUp: -page };
            if (e.key === "Escape") { e.preventDefault(); this.close(); return; }
            if (e.target.tagName === "SELECT") return;
            if (e.key in moves) {
                e.preventDefault();
                this.setActive(this.active + moves[e.key], true);
            } else if (e.key === "Enter") {
                e.preventDefault();
                this.pick(this.hits[this.active], e.shiftKey || e.ctrlKey);
            }
        }

        pick(c, keepOpen) {
            if (!c) return;
            noteRecent(c._tag);
            const cb = this.onPick;
            if (keepOpen && this.multi) {
                if (cb) cb(c);
                this.used.add(c._tag);
                this.paint(true);
                this.search.focus();
                this.search.select();
                return;
            }
            this.close();
            if (cb) cb(c);
        }
    }

    function escapeHtml(s) {
        return String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
    }

    // -------------------------------------------------------------- stack

    // ------------------------------------------------------ merge & export

    const EXPORT_KEY = "lora-mixer-export";
    const METHODS = [
        ["concat", "Exact", "Stacks the LoRAs' ranks. The file gives exactly what the list gives now; its rank is the sum of their ranks."],
        ["svd", "SVD", "Exact stack, then reduced to a rank or to the share of each layer's strength to keep. Smaller file, a little detail lost. With one LoRA on, this is remake dimension."],
        ["ties", "TIES", "Per layer, each LoRA keeps its strongest changes (density), one sign wins per weight, and only what agrees is summed. For LoRAs that fight each other."],
        ["dare", "DARE", "Each LoRA drops changes at random (keeping density) and is rescaled before the sum. Optional sign vote as in TIES."],
    ];

    // ------------------------------------------------------- metadata editor

    // Header metadata keys shown as fields (kohya's ss_* and the modelspec ones).
    const META_FIELDS = [
        ["ss_output_name", "Name", "The LoRA's own name (ss_output_name). With the WebUI's \"Alias from file\" setting it is the name used in the prompt."],
        ["modelspec.title", "Title", "modelspec.title"],
        ["modelspec.author", "Author", "modelspec.author"],
        ["modelspec.trigger_phrase", "Trigger words", "modelspec.trigger_phrase"],
        ["modelspec.tags", "Tags", "modelspec.tags, comma separated"],
        ["ss_base_model_version", "Base model", "ss_base_model_version, e.g. sdxl_base_v1-0, sd_v1, flux1"],
        ["modelspec.license", "License", "modelspec.license"],
        ["modelspec.description", "Description", "modelspec.description", true],
    ];
    const CARD_FIELDS = [
        ["activation text", "Activation text", "Words the WebUI adds with the LoRA; the mixer offers them as trigger words."],
        ["preferred weight", "Preferred weight", "The weight the LoRA gets when added (0: the WebUI's default)."],
        ["negative text", "Negative text", "Words for the negative prompt."],
        ["sd version", "SD version", "SD1, SD2, SDXL or Unknown: which models the WebUI shows it for."],
        ["description", "Description", "Shown on the LoRA's card.", true],
        ["notes", "Notes", "Your notes.", true],
    ];

    class MetaPanel {
        constructor(stack) {
            this.stack = stack;
            this.node = el("div", "lrm-export lrm-meta");
            this.node.hidden = true;
            this.data = null;
            this.build();
        }

        toggle() {
            this.node.hidden = !this.node.hidden;
            this.stack.metaBtn.classList.toggle("lrm-active", !this.node.hidden);
            if (!this.node.hidden) {
                this.fillChoices();
                this.load(this.pick.value);
            }
        }

        fillChoices() {
            const keep = this.pick.value;
            this.pick.innerHTML = "";
            for (const i of this.stack.items) {
                const o = el("option");
                o.value = i.name;
                o.textContent = i.name + (i.on ? "" : "  (off)");
                this.pick.append(o);
            }
            const first = this.stack.items.find((i) => i.on) || this.stack.items[0];
            if ([...this.pick.options].some((o) => o.value === keep)) this.pick.value = keep;
            else if (first) this.pick.value = first.name;
        }

        field(label, input, hint) {
            const f = el("label", "lrm-field lrm-meta-field");
            f.append(el("span", "lrm-field-label", label), input);
            if (hint) f.title = hint;
            return f;
        }

        input(long) {
            const i = el(long ? "textarea" : "input", "lrm-text" + (long ? " lrm-meta-long" : ""));
            if (!long) i.type = "text";
            return i;
        }

        build() {
            const head = el("div", "lrm-blocks-head");
            head.append(el("span", "lrm-blocks-title", "Metadata"), el("span", "lrm-spacer"));
            const close = iconButton("close", "Close");
            close.addEventListener("click", () => this.toggle());
            head.append(close);

            this.pick = el("select", "lrm-select lrm-meta-pick");
            this.pick.addEventListener("change", () => this.load(this.pick.value));
            this.fileName = this.input();
            this.fileName.title = "The file name, without .safetensors. Renaming also renames its preview, .json and .civitai.info.";
            this.fileInfo = el("span", "lrm-note");
            const fileGroup = this.group("File", this.field("LoRA", this.pick, "A LoRA of the list"),
                this.field("File name", this.fileName), this.fileInfo);

            this.metaInputs = {};
            const metaFields = META_FIELDS.map(([key, label, hint, long]) => {
                const i = this.input(long);
                i.addEventListener("input", () => this.setMeta(key, i.value));
                this.metaInputs[key] = i;
                return this.field(label, i, hint);
            });
            const metaGroup = this.group("In the file", ...metaFields);

            this.cardInputs = {};
            const cardFields = CARD_FIELDS.map(([key, label, hint, long]) => {
                let i = this.input(long);
                if (key === "sd version") {
                    i = el("select", "lrm-select");
                    for (const v of ["", "SD1", "SD2", "SDXL", "Unknown"]) {
                        i.append(Object.assign(el("option"), { value: v, textContent: v || "(not set)" }));
                    }
                }
                this.cardInputs[key] = i;
                return this.field(label, i, hint);
            });
            const cardGroup = this.group("WebUI card (.json beside the file)", ...cardFields);

            this.table = el("div", "lrm-meta-table");
            const addKey = el("button", "lrm-chip", "+ Add Key");
            addKey.type = "button";
            addKey.addEventListener("click", () => {
                let k = "new_key", n = 1;
                while (k in this.meta) k = `new_key_${++n}`;
                this.meta[k] = "";
                this.renderTable(k);
            });
            const rawGroup = this.group("All keys in the file", this.table, addKey);

            this.backup = el("input");
            this.backup.type = "checkbox";
            const backupL = el("label", "lrm-check");
            backupL.append(this.backup, el("span", "", "Keep a backup (.bak) of the file"));
            this.saveBtn = el("button", "lrm-btn lrm-export-run", ICON.tag + "<span>Save</span>");
            this.saveBtn.type = "button";
            this.saveBtn.addEventListener("click", () => this.save());
            this.status = el("div", "lrm-note lrm-export-status");
            const foot = el("div", "lrm-export-foot");
            foot.append(this.saveBtn, backupL, this.status);
            const warn = el("div", "lrm-note", "Saving changes to the file's own metadata gives the file a new hash, so a lookup by hash (Civitai) no longer finds it. The WebUI card and the file name do not touch the file's contents.");
            this.node.append(head, fileGroup, metaGroup, cardGroup, rawGroup, warn, foot);
        }

        group(title, ...children) {
            const g = el("div", "lrm-group lrm-export-group");
            g.append(el("div", "lrm-group-title", title));
            const body = el("div", "lrm-export-fields");
            body.append(...children);
            g.append(body);
            return g;
        }

        load(name) {
            if (!name) {
                this.status.textContent = "Add a LoRA to the list to edit its metadata.";
                return;
            }
            this.status.textContent = "Reading…";
            fetch("./lora-mixer/meta?name=" + encodeURIComponent(name)).then((r) => r.json()).then((d) => {
                if (!d.ok) { this.status.textContent = d.error; return; }
                this.data = d;
                this.meta = Object.assign({}, d.metadata);
                this.fileName.value = d.file.replace(/\.safetensors$/i, "");
                this.fileInfo.textContent = `${(d.size / 1048576).toFixed(1)} MB · ${d.folder}`;
                for (const [k, i] of Object.entries(this.cardInputs)) {
                    const v = d.card[k] === 0 ? "" : String(d.card[k] ?? "");
                    if (i.tagName === "SELECT" && v && ![...i.options].some((o) => o.value === v)) {
                        i.append(Object.assign(el("option"), { value: v, textContent: v }));
                    }
                    i.value = v;
                }
                this.syncFields();
                this.renderTable();
                this.status.textContent = `${Object.keys(this.meta).length} keys in the file.`;
            }).catch((e) => { this.status.textContent = "Could not read: " + e; });
        }

        setMeta(key, value) {
            if (!this.meta) return;
            if (value === "") delete this.meta[key];
            else this.meta[key] = value;
            const row = this.table.querySelector(`[data-key="${CSS.escape(key)}"]`);
            if (row && key in this.meta) row.querySelector("textarea").value = value;
            else this.renderTable();
        }

        syncFields() {
            for (const [k, i] of Object.entries(this.metaInputs)) i.value = this.meta[k] ?? "";
        }

        renderTable(focusKey) {
            this.table.innerHTML = "";
            for (const k of Object.keys(this.meta).sort((a, b) => a.localeCompare(b))) {
                const row = el("div", "lrm-meta-row");
                row.dataset.key = k;
                const key = el("input", "lrm-text lrm-meta-key");
                key.type = "text";
                key.value = k;
                key.addEventListener("change", () => {
                    const nk = key.value.trim();
                    if (!nk || nk === k) { key.value = k; return; }
                    if (nk in this.meta) { this.status.textContent = `${nk} already exists.`; key.value = k; return; }
                    const out = {};
                    for (const [a, b] of Object.entries(this.meta)) out[a === k ? nk : a] = b;
                    this.meta = out;
                    this.syncFields();
                    this.renderTable();
                });
                const val = el("textarea", "lrm-text lrm-meta-val");
                val.value = this.meta[k];
                val.rows = Math.min(6, Math.max(1, Math.ceil(String(this.meta[k]).length / 90)));
                val.addEventListener("input", () => {
                    this.meta[k] = val.value;
                    if (this.metaInputs[k]) this.metaInputs[k].value = val.value;
                });
                const del = iconButton("close", `Delete ${k}`);
                del.addEventListener("click", () => {
                    delete this.meta[k];
                    this.syncFields();
                    this.renderTable();
                });
                row.append(key, val, del);
                this.table.append(row);
                if (k === focusKey) setTimeout(() => key.select(), 0);
            }
            if (!Object.keys(this.meta).length) this.table.append(el("div", "lrm-note", "The file has no metadata."));
        }

        save() {
            if (!this.data) return;
            const card = {};
            for (const [k, i] of Object.entries(this.cardInputs)) card[k] = i.value;
            const old = this.data.name;
            const body = { name: old, metadata: this.meta, card, file_name: this.fileName.value.trim(), backup: this.backup.checked };
            this.saveBtn.disabled = true;
            this.status.textContent = "Saving…";
            fetch("./lora-mixer/meta", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
                .then((r) => r.json())
                .then((d) => {
                    if (!d.ok) { this.status.textContent = "Not saved: " + d.error; return; }
                    if (d.name !== old) {
                        for (const i of this.stack.items) if (i.name === old) i.name = d.name;
                        this.stack.change();
                    }
                    this.data = d;
                    this.status.textContent = "Saved" + (d.name !== old ? `, renamed to ${d.name}` : "") + ".";
                    loadCatalog(true).then(() => { this.stack.render(); this.fillChoices(); this.pick.value = d.name; });
                })
                .catch((e) => { this.status.textContent = "Not saved: " + e; })
                .finally(() => { this.saveBtn.disabled = false; });
        }
    }

    class ExportPanel {
        constructor(stack) {
            this.stack = stack;
            this.prefs = Object.assign({ method: "concat", rank: 64, energy: 0, density: 90, sign: false, average: false,
                seed: 0, dtype: "fp16", folder: "", bake: true, meta: "new" }, loadJSON(EXPORT_KEY, {}));
            this.node = el("div", "lrm-export");
            this.node.hidden = true;
            this.build();
        }

        savePrefs() {
            const { name, ...keep } = this.prefs;
            try { localStorage.setItem(EXPORT_KEY, JSON.stringify(keep)); } catch (e) { /* storage unavailable */ }
        }

        toggle() {
            this.node.hidden = !this.node.hidden;
            this.stack.exportBtn.classList.toggle("lrm-active", !this.node.hidden);
            if (!this.node.hidden) {
                if (!this.nameTouched) this.nameInput.value = this.suggestName();
                this.refresh();
            }
        }

        rows() {
            return this.stack.items.filter((i) => i.on && !i.out);
        }

        suggestName() {
            const names = this.rows().map((i) => i.name.replace(/[^\w.-]+/g, "_"));
            if (!names.length) return "";
            const m = this.prefs.method;
            const rank = Number(this.prefs.rank) > 0 ? `_r${this.prefs.rank}` : "";
            const suffix = m === "svd" ? (rank || `_e${this.prefs.energy}`) : m === "concat" ? "" : `_${m}${rank}`;
            if (names.length === 1) return `${names[0]}${suffix || "_copy"}`;
            const base = names.slice(0, 3).join("-") + (names.length > 3 ? `-${names.length - 3}more` : "");
            return `${base}_merged${suffix}`.slice(0, 140);
        }

        field(label, input, hint) {
            const f = el("label", "lrm-field");
            f.append(el("span", "lrm-field-label", label), input);
            if (hint) f.title = hint;
            return f;
        }

        number(key, min, max, step) {
            const i = el("input", "lrm-num lrm-num-wide");
            i.type = "number"; i.min = min; i.max = max; i.step = step || 1;
            i.value = this.prefs[key];
            i.addEventListener("change", () => { this.prefs[key] = parseFloat(i.value) || 0; this.savePrefs(); this.refresh(); });
            return i;
        }

        check(key, label, hint) {
            const l = el("label", "lrm-check");
            const c = el("input"); c.type = "checkbox"; c.checked = !!this.prefs[key];
            c.addEventListener("change", () => { this.prefs[key] = c.checked; this.savePrefs(); this.refresh(); });
            l.append(c, el("span", "", label));
            if (hint) l.title = hint;
            return l;
        }

        seg(key, options) {
            const box = el("div", "lrm-seg");
            box._buttons = options.map(([value, label, about]) => {
                const b = el("button", "lrm-btn lrm-seg-btn", label);
                b.type = "button"; b.title = about || "";
                b.addEventListener("click", () => { this.prefs[key] = value; this.savePrefs(); this.refresh(); });
                b._value = value;
                box.append(b);
                return b;
            });
            return box;
        }

        group(title, ...children) {
            const g = el("div", "lrm-group lrm-export-group");
            g.append(el("div", "lrm-group-title", title));
            const body = el("div", "lrm-export-fields");
            body.append(...children);
            g.append(body);
            return g;
        }

        build() {
            const head = el("div", "lrm-blocks-head");
            head.append(el("span", "lrm-blocks-title", "Merge & export"), el("span", "lrm-spacer"));
            const close = iconButton("close", "Close");
            close.addEventListener("click", () => this.toggle());
            head.append(close);

            this.source = el("div", "lrm-note lrm-export-source");
            this.bake = this.check("bake", "Bake in the list's weights (weight, TE / UNet, block weights)",
                "On: the file reproduces the list as it is now, to be used at weight 1. Off: every LoRA at 1, no block weights.");

            this.methodSeg = this.seg("method", METHODS);
            this.methodAbout = el("div", "lrm-note");

            this.rankIn = this.number("rank", 1, 1024);
            this.energyIn = this.number("energy", 0, 100, 0.5);
            this.densityIn = this.number("density", 1, 100);
            this.seedIn = this.number("seed", 0, 2 ** 31 - 1);
            this.rankField = this.field("Rank", this.rankIn, "Rank of every layer in the new file (at most). Empty or 0: the sum of the input ranks (TIES / DARE) or no limit (SVD with energy).");
            this.energyField = this.field("Keep energy %", this.energyIn, "SVD: per layer, keep the fewest ranks that hold this share of the layer's strength (squared singular values). 0 = off: use Rank only. 99 is a good start.");
            this.densityField = this.field("Density %", this.densityIn, "Share of each LoRA's changes that is kept before the sum.");
            this.seedField = this.field("Seed", this.seedIn, "DARE's random drop.");
            this.signCheck = this.check("sign", "Sign vote", "Keep only the changes that agree with the sign most LoRAs push a weight to (TIES does this always).");
            this.avgCheck = this.check("average", "Average, not sum", "Off: changes add up, as LoRAs stack in the WebUI. On: averaged where several LoRAs change a weight (weaker).");

            this.nameInput = el("input", "lrm-text");
            this.nameInput.type = "text";
            this.nameInput.placeholder = "file name";
            this.nameInput.addEventListener("input", () => { this.nameTouched = !!this.nameInput.value; });
            this.folderInput = el("input", "lrm-text");
            this.folderInput.type = "text";
            this.folderInput.placeholder = "LoRA folder (top level)";
            this.folderInput.value = this.prefs.folder || "";
            this.folderList = el("datalist");
            this.folderList.id = `lora_mixer_export_folders_${this.stack.tab}`;
            this.folderInput.setAttribute("list", this.folderList.id);
            this.folderInput.addEventListener("change", () => { this.prefs.folder = this.folderInput.value.trim(); this.savePrefs(); });
            this.dtypeSeg = this.seg("dtype", [["fp16", "fp16", "Half precision: the usual LoRA size."], ["bf16", "bf16", "Half precision with fp32's range; fine for Flux and other transformer LoRAs."], ["fp32", "fp32", "Full precision, twice the size."]]);
            this.metaSeg = this.seg("meta", [
                ["new", "Create new", "Only what says what the LoRA is for (base model, network type), taken from the first LoRA."],
                ["new_no_name", "New, no output name", "As Create new, without ss_output_name."],
                ["merge", "Merge", "The first LoRA's metadata, every LoRA's metadata kept whole (sshs_cp0, sshs_cp1…) and the tag frequencies of all of them added together."],
                ["save_all", "Save all", "The first LoRA's metadata, and every LoRA's metadata kept whole (sshs_cp0, sshs_cp1…). Tags are not merged."],
                ["first", "Use first LoRA", "The first LoRA's metadata as it is (training settings, tags, comments)."],
            ]);
            this.overwrite = this.check("overwrite", "Overwrite", "Replace a file of the same name.");
            this.prefs.overwrite = false;

            this.runBtn = el("button", "lrm-btn lrm-export-run", ICON.merge + "<span>Export</span>");
            this.runBtn.type = "button";
            this.runBtn.addEventListener("click", () => this.run());
            this.status = el("div", "lrm-note lrm-export-status");
            this.useBtn = el("button", "lrm-btn lrm-reset", "Use it in the list");
            this.useBtn.type = "button";
            this.useBtn.hidden = true;
            this.useBtn.title = "Switch the merged LoRAs off and add the new file at weight 1";
            this.useBtn.addEventListener("click", () => this.useResult());

            this.methodGroup = this.group("Method", this.methodSeg, this.methodAbout);
            this.paramGroup = this.group("Rank", this.rankField, this.energyField, this.densityField, this.signCheck, this.avgCheck, this.seedField);
            const outGroup = this.group("Output", this.field("Name", this.nameInput), this.field("Folder", this.folderInput),
                this.folderList, this.field("Precision", this.dtypeSeg), this.overwrite);
            const metaGroup = this.group("Metadata", this.metaSeg, el("div", "lrm-note",
                "In every mode the rank, alpha, precision, name and the merge recipe (lora_mixer_merge) describe the new file; old file hashes are dropped."));
            const foot = el("div", "lrm-export-foot");
            foot.append(this.runBtn, this.useBtn, this.status);
            const src = this.group("Source", this.source, this.bake);
            this.node.append(head, src, this.methodGroup, this.paramGroup, outGroup, metaGroup, foot);
        }

        refresh() {
            if (this.node.hidden) return;
            const rows = this.rows();
            const split = this.stack.split;
            this.source.textContent = rows.length
                ? rows.map((i) => {
                    const w = split ? `TE ${i.te} / UNet ${i.unet}` : `${i.w}`;
                    return `${i.name} (${w}${i.lbw && !isNeutral(i.lbw) ? ", blocks" : ""})`;
                }).join(" · ")
                : "No LoRA is on. Switch on the LoRAs to merge, or one LoRA to resize.";
            const m = this.prefs.method;
            for (const [s, key] of [[this.methodSeg, "method"], [this.dtypeSeg, "dtype"], [this.metaSeg, "meta"]]) {
                s._buttons.forEach((b) => b.classList.toggle("lrm-active", b._value === this.prefs[key]));
            }
            this.methodAbout.textContent = (METHODS.find((x) => x[0] === m) || METHODS[0])[2];
            // Only what the method uses. Inline and !important: some themes give
            // every label display:flex !important, which beat [hidden] (Sign vote
            // and Average showed under SVD).
            const tiesDare = m === "ties" || m === "dare";
            showIf(this.paramGroup, m !== "concat");
            showIf(this.energyField, m === "svd");
            showIf(this.densityField, tiesDare);
            showIf(this.signCheck, m === "dare");
            showIf(this.avgCheck, tiesDare);
            showIf(this.seedField, m === "dare");
            if (catalog && this.folderList.childElementCount === 0) {
                const folders = [...new Set(catalog.map((c) => c.folder).filter(Boolean))].sort();
                folders.forEach((f) => { const o = el("option"); o.value = f; this.folderList.append(o); });
            }
            if (!this.nameTouched && !this.running) this.nameInput.value = this.suggestName();
            this.runBtn.disabled = !rows.length || this.running;
        }

        run() {
            const rows = this.rows();
            if (!rows.length || this.running) return;
            const name = this.nameInput.value.trim() || this.suggestName();
            this.nameInput.value = name;
            this.running = true;
            this.useBtn.hidden = true;
            this.refresh();
            this.status.textContent = "Starting…";
            const poll = setInterval(() => {
                fetch("./lora-mixer/merge-progress").then((r) => r.json()).then((p) => {
                    if (this.running && p.running) this.status.textContent = p.total ? `${p.stage}… ${p.done} / ${p.total} layers` : `${p.stage}…`;
                }).catch(() => {});
            }, 600);
            const body = {
                state: { split: this.stack.split, items: this.stack.items }, method: this.prefs.method,
                rank: this.prefs.rank, energy: this.prefs.energy, density: this.prefs.density, sign_vote: this.prefs.sign,
                average: this.prefs.average, seed: this.prefs.seed, dtype: this.prefs.dtype, bake: this.prefs.bake,
                metadata: this.prefs.meta, name, folder: this.folderInput.value.trim(), overwrite: !!this.prefs.overwrite,
            };
            fetch("./lora-mixer/merge", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
                .then((r) => r.json())
                .then((d) => {
                    if (!d || !d.ok) {
                        this.status.textContent = "Not saved: " + ((d && d.error) || "unknown error");
                        this.status.classList.add("lrm-export-error");
                        return;
                    }
                    this.status.classList.remove("lrm-export-error");
                    const mb = (d.size / 1048576).toFixed(1);
                    const rank = d.rank_min === d.rank_max ? `rank ${d.rank_max}` : `rank ${d.rank_min}–${d.rank_max}`;
                    const parts = [`Saved ${d.name}.safetensors: ${d.modules} layers, ${rank}, ${mb} MB, ${d.seconds}s on ${d.device}.`];
                    if (d.exact_error != null) {
                        const pct = d.exact_error * 100;
                        parts.push(`Differs from the list by ${pct < 0.001 ? "less than 0.001" : pct.toFixed(3)}% (before ${this.prefs.dtype} rounding).`);
                    }
                    if (d.kept_energy != null) parts.push(`Kept ${(d.kept_energy * 100).toFixed(1)}% of the strength on average (worst layer ${(d.kept_energy_min * 100).toFixed(1)}%).`);
                    if (d.unsupported && d.unsupported.length) parts.push(`Copied unchanged (LoHa / LoKr / DoRA): ${d.unsupported.map((u) => u[0]).join(", ")}.`);
                    if (this.prefs.bake) parts.push("Use it at weight 1 with no block weights.");
                    this.status.textContent = parts.join(" ");
                    this.result = d;
                    this.useBtn.hidden = false;
                    this.nameTouched = false;
                    loadCatalog(true).then(() => this.stack.render());
                })
                .catch((e) => { this.status.textContent = "Not saved: " + e; })
                .finally(() => { clearInterval(poll); this.running = false; this.refresh(); });
        }

        useResult() {
            const d = this.result;
            if (!d) return;
            const merged = new Set(this.rows().map((i) => i.name));
            this.stack.items.forEach((i) => { if (merged.has(i.name)) i.on = false; });
            const c = findLora(d.name);
            const name = c ? c.tag : d.name;
            if (!this.stack.items.some((i) => i.name.toLowerCase() === name.toLowerCase())) {
                this.stack.items.push({ name, on: true, w: 1, te: 1, unet: 1, lbw: null, out: false });
            }
            this.useBtn.hidden = true;
            this.stack.change();
        }
    }

    class Stack {
        constructor(tab) {
            this.tab = tab;
            this.items = [];
            this.split = false;
            this.openTriggers = new Set();
            this.openBlocks = new Set();
            this.lastWritten = null;
            this.root = el("div", "lrm-root");
            this.build();
        }

        get textarea() {
            return $(`#lora_mixer_state_${this.tab} textarea`);
        }

        // --- state <-> textbox
        readState() {
            const ta = this.textarea;
            if (!ta || ta.value === this.lastWritten) return false;
            let s = {};
            try { s = JSON.parse(ta.value || "{}"); } catch (e) { s = {}; }
            this.split = !!s.split;
            this.items = (s.items || []).map((i) => ({
                name: String(i.name), on: i.on !== false,
                w: Number(i.w ?? 1), te: Number(i.te ?? i.w ?? 1), unet: Number(i.unet ?? i.w ?? 1),
                lbw: Array.isArray(i.lbw) ? i.lbw.map(Number) : null,
                out: !!i.out,
            }));
            this.lastWritten = ta.value;
            this.render();
            return true;
        }

        save() {
            const ta = this.textarea;
            if (!ta) return;
            const value = JSON.stringify({ split: this.split, items: this.items }, (k, v) => (k.startsWith("_") ? undefined : v));
            this.lastWritten = value;
            if (ta.value !== value) {
                ta.value = value;
                fire(ta);
            }
        }

        change() {
            this.save();
            this.render();
        }

        // --- UI
        build() {
            const bar = el("div", "lrm-bar");
            this.addBtn = el("button", "lrm-btn lrm-add lrm-open-picker", ICON.add + "<span>Add LoRA</span>");
            this.addBtn.type = "button";
            this.addBtn.addEventListener("click", () => this.picker.open((c) => this.add(c), true));
            this.allBtn = iconButton("all", "Turn every LoRA on / off", "lrm-all");
            this.allBtn.addEventListener("click", () => {
                const on = !this.items.every((i) => i.on);
                this.items.forEach((i) => (i.on = on));
                this.change();
            });
            this.splitBtn = iconButton("split", "Separate weights for the UNet and the text encoder", "lrm-split");
            this.splitBtn.addEventListener("click", () => {
                this.split = !this.split;
                this.items.forEach((i) => {
                    if (this.split) { i.te = i.w; i.unet = i.w; } else { i.w = i.unet; }
                });
                this.change();
            });
            this.count = el("span", "lrm-count");
            this.exportBtn = iconButton("merge", "Merge & export: save the LoRAs that are on as one LoRA file, or resize one", "lrm-export-btn");
            this.exportBtn.addEventListener("click", () => this.exporter.toggle());
            this.metaBtn = iconButton("tag", "Metadata: edit a LoRA's name, tags, trigger words and other metadata by hand", "lrm-meta-btn");
            this.metaBtn.addEventListener("click", () => this.metaPanel.toggle());
            bar.append(this.addBtn, this.count, el("span", "lrm-spacer"), this.metaBtn, this.exportBtn, this.splitBtn, this.allBtn);
            this.list = el("div", "lrm-list");
            this.picker = new Picker(this);
            this.exporter = new ExportPanel(this);
            this.metaPanel = new MetaPanel(this);
            this.root.append(bar, this.picker.node, this.exporter.node, this.metaPanel.node, this.list);
        }

        add(c) {
            if (this.items.some((i) => i.name.toLowerCase() === String(c.tag).toLowerCase())) return;
            const w = round(Number(c.weight) || 1);
            this.items.push({ name: c.tag, on: true, w, te: w, unet: w, lbw: null, out: false });
            this.change();
        }

        weightControl(item, key, label) {
            const box = el("span", "lrm-weight");
            if (label) box.append(el("span", "lrm-wlabel", label));
            const minus = iconButton("minus", `Lower ${label || "weight"} by ${STEP}`);
            const plus = iconButton("plus", `Raise ${label || "weight"} by ${STEP}`);
            const input = el("input", "lrm-num");
            input.type = "number";
            input.step = String(STEP);
            input.value = String(item[key]);
            const set = (v) => {
                if (!Number.isFinite(v)) return;
                item[key] = round(v);
                this.change();
            };
            minus.addEventListener("click", () => set(item[key] - STEP));
            plus.addEventListener("click", () => set(item[key] + STEP));
            input.addEventListener("change", () => set(parseFloat(input.value)));
            input.addEventListener("keydown", (e) => { if (e.key === "Enter") input.blur(); });
            box.append(minus, input, plus);
            return box;
        }

        render() {
            const shown = this.items.filter((i) => !i.out);
            const out = this.items.length - shown.length;
            this.count.textContent = shown.length ? `${shown.filter((i) => i.on).length} of ${shown.length} on` : "";
            this.splitBtn.classList.toggle("lrm-active", this.split);
            if (this.exporter) this.exporter.refresh();
            if (this.metaPanel && !this.metaPanel.node.hidden) this.metaPanel.fillChoices();
            this.allBtn.classList.toggle("lrm-active", shown.length > 0 && shown.every((i) => i.on));
            this.list.innerHTML = "";
            if (out) {
                this.list.append(el("div", "lrm-note lrm-out-note",
                    `${out} LoRA${out > 1 ? "s are" : " is"} in the prompt while LoRA Mixer is off. Turn it on to bring ${out > 1 ? "them" : "it"} back here.`));
            }
            if (!shown.length) {
                if (!out) this.list.append(el("div", "lrm-empty", "No LoRAs yet. Use Add LoRA, click a LoRA in the sidebar, or paste parameters from an image while LoRA Mixer is on."));
                return;
            }
            this.items.forEach((item, idx) => { if (!item.out) this.list.append(this.row(item, idx)); });
        }

        // ---- LoRAs between the list and the prompt
        enabled() {
            const real = enabledToggle(this.tab);
            return !!(real && real.checked);
        }

        convert(direction) {
            if (this.busy) return Promise.resolve();
            const box = this.promptBox();
            if (!box) return Promise.resolve();
            this.busy = true;
            const sent = box.value;
            return fetch("./lora-mixer/convert", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ direction, prompt: sent, state: { split: this.split, items: this.items } }),
            }).then((r) => r.json()).then((d) => {
                if (!d || !d.state) return;
                if (box.value !== sent) return;      // the prompt changed meanwhile; try again next time
                this.settledPrompt = d.prompt;       // nothing more to take from this text
                this.split = !!d.state.split;
                this.items = d.state.items.map((i) => ({ ...i, out: !!i.out }));
                if (d.prompt !== sent) {
                    box.value = d.prompt;
                    fire(box);
                }
                this.change();
            }).catch(() => {}).finally(() => { this.busy = false; });
        }

        // While on, <lora> tags that show up in the prompt (paste, Send to, sidebar
        // clicks, a finished typed tag) move into the list; never while typing in it.
        absorbFromPrompt() {
            if (!this.enabled() || this.busy) return;
            if (typeof opts !== "undefined" && opts && opts.lora_mixer_absorb === false) return;
            const box = this.promptBox();
            if (!box || document.activeElement === box) return;
            if (box.value === this.settledPrompt && !this.items.some((i) => i.out)) return;
            // Full generation parameters waiting for the paste button: leave them to it.
            if (/\n\s*(Negative prompt:|Steps: )/.test(box.value)) return;
            const hasTag = /<lora:[^:>]+(?::[^>]*)?>/i.test(box.value);
            const hasOut = this.items.some((i) => i.out);
            if (hasTag || hasOut) this.convert("in");
        }

        row(item, idx) {
            const info = findLora(item.name);
            const row = el("div", "lrm-row" + (item.on ? "" : " lrm-off"));
            row.draggable = false;
            row.dataset.index = idx;

            const grip = el("span", "lrm-grip", ICON.grip);
            grip.title = "Drag to reorder";
            grip.addEventListener("mousedown", () => (row.draggable = true));
            row.addEventListener("dragstart", (e) => {
                e.dataTransfer.setData("text/plain", String(idx));
                row.classList.add("lrm-dragging");
            });
            row.addEventListener("dragend", () => { row.draggable = false; row.classList.remove("lrm-dragging"); });
            row.addEventListener("dragover", (e) => { e.preventDefault(); row.classList.add("lrm-dropzone"); });
            row.addEventListener("dragleave", () => row.classList.remove("lrm-dropzone"));
            row.addEventListener("drop", (e) => {
                e.preventDefault();
                row.classList.remove("lrm-dropzone");
                const from = parseInt(e.dataTransfer.getData("text/plain"), 10);
                if (!Number.isInteger(from) || from === idx) return;
                const [moved] = this.items.splice(from, 1);
                this.items.splice(idx, 0, moved);
                this.change();
            });

            const toggle = el("label", "lrm-switch");
            const cb = el("input");
            cb.type = "checkbox";
            cb.checked = item.on;
            cb.title = item.on ? "On" : "Off";
            cb.addEventListener("change", () => { item.on = cb.checked; this.change(); });
            toggle.append(cb, el("span", "lrm-slider"));

            const thumb = el("span", "lrm-thumb");
            if (info && info.preview) {
                const img = el("img");
                img.loading = "lazy";
                img.src = info.preview;
                thumb.append(img);
            }

            const name = el("button", "lrm-name lrm-open-picker");
            name.type = "button";
            name.textContent = info ? info.name : item.name;
            name.title = (info ? "" : "Not found in the LoRA folders. ") + "Click to choose another LoRA";
            if (catalog && !info) name.classList.add("lrm-missing");
            name.addEventListener("click", () => this.picker.open((c) => {
                item.name = c.tag;
                this.change();
            }));

            const weights = el("span", "lrm-weights");
            if (this.split) {
                weights.append(this.weightControl(item, "te", "TE"), this.weightControl(item, "unet", "UNet"));
            } else {
                weights.append(this.weightControl(item, "w", ""));
            }

            const actions = el("span", "lrm-actions");
            const bb = iconButton("blocks", "Block weights", "lrm-blocks-btn");
            const preset = presetFor(item.lbw);
            const hasLbw = !!item.lbw && !isNeutral(item.lbw);
            bb.title = hasLbw ? `Block weights: ${preset || (item.lbw.length > 20 ? "custom" : item.lbw.join(", "))}` : "Block weights (off)";
            bb.addEventListener("click", () => {
                if (this.openBlocks.has(item.name)) this.openBlocks.delete(item.name);
                else this.openBlocks.add(item.name);
                (blockInfo ? Promise.resolve() : loadBlockInfo()).then(() => this.render());
            });
            bb.classList.toggle("lrm-active", hasLbw);
            bb.classList.toggle("lrm-open", this.openBlocks.has(item.name));
            actions.append(bb);
            const triggers = info ? info.triggers : [];
            if (triggers.length) {
                const tb = iconButton("tag", "Trigger words", "lrm-trigger-btn");
                tb.classList.toggle("lrm-active", this.openTriggers.has(item.name));
                tb.addEventListener("click", () => {
                    if (this.openTriggers.has(item.name)) this.openTriggers.delete(item.name);
                    else this.openTriggers.add(item.name);
                    this.render();
                });
                actions.append(tb);
            }
            const rm = iconButton("remove", "Remove", "lrm-remove");
            rm.addEventListener("click", () => {
                this.items.splice(idx, 1);
                this.change();
            });
            actions.append(rm);

            const main = el("div", "lrm-row-main");
            main.append(grip, toggle, thumb, name, weights, actions);
            row.append(main);

            if (triggers.length && this.openTriggers.has(item.name)) {
                const chips = el("div", "lrm-chips");
                const inPrompt = this.promptText().toLowerCase();
                for (const w of triggers) {
                    const chip = el("button", "lrm-chip" + (inPrompt.includes(w.toLowerCase()) ? " lrm-chip-used" : ""));
                    chip.type = "button";
                    chip.textContent = w;
                    chip.title = "Add to the prompt";
                    chip.addEventListener("click", () => { this.insertWords([w]); this.render(); });
                    chips.append(chip);
                }
                if (triggers.length > 1) {
                    const allChip = el("button", "lrm-chip lrm-chip-all", "Add all");
                    allChip.type = "button";
                    allChip.addEventListener("click", () => { this.insertWords(triggers); this.render(); });
                    chips.append(allChip);
                }
                row.append(chips);
            }
            if (this.openBlocks.has(item.name) && blockInfo) row.append(this.blockEditor(item, info));
            return row;
        }

        blockEditor(item, info) {
            const box = el("div", "lrm-blocks");
            const modelFam = blockInfo.family;
            // Layouts that fit the LoRA: SD 1.x / SDXL for a UNet LoRA, the transformer
            // ones for a DiT LoRA (all when it cannot be told), plus the model's own.
            const isSd = (f) => f === "sdxl" || f === "sd1";
            const arch = info && info.arch;
            let fams = Object.keys(blockInfo.layouts).filter((f) => !arch || (arch === "sd") === isSd(f) || f === modelFam);
            if (!fams.length) fams = Object.keys(blockInfo.layouts);
            // The layout: the one the values are in, else the one last chosen, else the
            // model's when it fits the LoRA, else the one the LoRA's keys point to.
            const own = info && info.fam && blockInfo.layouts[info.fam] ? info.fam : null;
            const modelFits = blockInfo.layouts[modelFam] && (!arch || (arch === "sd") === isSd(modelFam));
            let fam = familyOf(item.lbw) || item._fam || (modelFits ? modelFam : own) || (arch === "dit" ? fams.find((f) => !isSd(f)) : "sdxl");
            if (!blockInfo.layouts[fam]) fam = fams[0];
            if (!fams.includes(fam)) fams.push(fam);
            const names = blockInfo.layouts[fam] || [];
            const vals = item.lbw && familyOf(item.lbw) === fam ? item.lbw.slice() : names.map(() => 1);
            const graph = weightGraph(names, vals, (next) => {
                item.lbw = isNeutral(next) ? null : next;
                item._fam = fam;
                this.change();
            });

            const head = el("div", "lrm-blocks-head");
            const famSel = el("span", "lrm-seg");
            for (const f of fams) {
                const b = el("button", "lrm-seg-btn" + (f === fam ? " lrm-active" : ""), escapeHtml(labelOf(f)));
                b.type = "button";
                b.title = f === modelFam ? "The loaded model's layout" : "Layout for another model family";
                b.addEventListener("click", () => {
                    if (f === fam) return;
                    item.lbw = null;
                    item._fam = f;
                    this.change();
                });
                famSel.append(b);
            }
            const reset = el("button", "lrm-btn lrm-reset", "Reset");
            reset.type = "button";
            reset.title = "Back to full weight in every block";
            reset.addEventListener("click", () => { item.lbw = null; this.change(); });
            head.append(el("span", "lrm-blocks-title", "Block weights"), famSel, el("span", "lrm-spacer"), reset);
            box.append(head);
            const hint = blocksHint(info, fam);
            if (hint) box.append(el("div", "lrm-note", hint));

            const presets = el("div", "lrm-chips lrm-presets");
            const current = presetFor(item.lbw);
            for (const p of blockInfo.presets) {
                if (!p.values[fam]) continue;
                const on = current === p.name || (!item.lbw && p.name === "All");
                const mine = (blockInfo.user_presets || []).includes(p.name);
                const chip = el("button", "lrm-chip" + (on ? " lrm-chip-on" : "") + (mine ? " lrm-chip-user" : ""), escapeHtml(p.name));
                chip.type = "button";
                chip.title = p.about;
                chip.addEventListener("click", (e) => {
                    if (e.target.closest(".lrm-chip-del")) return;
                    item.lbw = isNeutral(p.values[fam]) ? null : p.values[fam].slice();
                    item._fam = fam;
                    this.change();
                });
                chip.addEventListener("mouseenter", () => graph.ghost(p.values[fam]));
                chip.addEventListener("mouseleave", () => graph.ghost(null));
                if (mine) {
                    const del = el("span", "lrm-chip-del", "×");
                    del.title = `Delete your preset "${p.name}" for this layout`;
                    del.addEventListener("click", () => this.editPreset({ action: "delete", name: p.name, family: fam }));
                    chip.append(del);
                }
                presets.append(chip);
            }
            const curveSel = el("select", "lrm-select lrm-curve");
            curveSel.title = "SuperMerger's preset weights, drawn over this layout's blocks by depth. The text encoder keeps its value.";
            curveSel.append(Object.assign(el("option"), { value: "", textContent: "Preset Weights…" }));
            const option = (i) => Object.assign(el("option"), { value: String(i), textContent: CURVES[i][0] });
            if (names.every((n) => /^(BASE|IN\d+|M00|OUT\d+)$/.test(n))) {
                CURVES.forEach((_c, i) => curveSel.append(option(i)));
            } else {
                const groupsOf = new Set(names.filter((n) => n !== "BASE").map((n) => n.replace(/\d+$/, ""))).size;
                const early = Object.assign(el("optgroup"), { label: groupsOf > 1 ? "Early → late (each block group on its own)" : "Early → late" });
                const unet = Object.assign(el("optgroup"), { label: "UNet shapes (approximate on transformers)" });
                CURVES.forEach(([, c], i) => (isMonotonic(c) ? early : unet).append(option(i)));
                curveSel.append(early, unet);
                curveSel.title = "SuperMerger's preset weights. Early → late curves run from the first block to the last" +
                    (groupsOf > 1 ? " of each group (Flux: double blocks, then single blocks)" : "") +
                    ". The UNet shapes (V, A, ring, wrap) follow the UNet's middle, which a transformer does not have. The text encoder keeps its value.";
            }
            const curveOn = CURVES.findIndex(([, c]) => {
                const v = curveValues(c, names, fam, vals);
                return item.lbw && v.every((x, i) => Math.abs(x - vals[i]) < 1e-9);
            });
            curveSel.value = curveOn >= 0 ? String(curveOn) : "";
            curveSel.addEventListener("change", () => {
                if (curveSel.value === "") return;
                const next = curveValues(CURVES[Number(curveSel.value)][1], names, fam, vals);
                item.lbw = isNeutral(next) ? null : next;
                item._fam = fam;
                this.change();
            });
            presets.append(curveSel);
            const saveBtn = el("button", "lrm-chip lrm-chip-save", "+ Save Preset");
            saveBtn.type = "button";
            saveBtn.title = "Save these block weights as a preset of your own, for this layout. It is kept in user_presets.json and works in the prompt too (lbw=Name).";
            const saveRow = el("span", "lrm-preset-save");
            saveRow.hidden = true;
            const saveName = el("input", "lrm-text lrm-preset-name");
            saveName.type = "text";
            saveName.placeholder = "Preset Name";
            saveName.maxLength = 60;
            const saveOk = el("button", "lrm-btn lrm-reset", "Save");
            saveOk.type = "button";
            const saveMsg = el("span", "lrm-note lrm-preset-msg");
            saveRow.append(saveName, saveOk, saveMsg);
            saveBtn.addEventListener("click", () => {
                saveRow.hidden = !saveRow.hidden;
                if (!saveRow.hidden) saveName.focus();
            });
            const doSave = () => this.editPreset({ action: "save", name: saveName.value, family: fam, values: vals }, saveMsg);
            saveOk.addEventListener("click", doSave);
            saveName.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); doSave(); } });
            presets.append(saveBtn, saveRow);
            box.append(presets);

            const set = (idxs, v) => {
                if (!Number.isFinite(v)) return;
                const next = vals.slice();
                for (const i of idxs) next[i] = round(v);
                item.lbw = isNeutral(next) ? null : next;
                item._fam = fam;
                this.change();
            };
            const cellOf = (n, i, label) => {
                const cell = el("label", "lrm-cell" + (Math.abs(vals[i] - 1) > 1e-9 ? " lrm-cell-changed" : ""));
                cell.append(el("span", "lrm-cell-name", escapeHtml(label)));
                cell.title = n === "BASE" ? "BASE: the text encoder" : n;
                const input = el("input", "lrm-cell-num");
                input.type = "number";
                input.step = "0.1";
                input.value = String(vals[i]);
                input.addEventListener("change", () => set([i], parseFloat(input.value)));
                cell.append(input);
                return cell;
            };
            // Blocks grouped as the model has them: TE, then input / middle / output
            // blocks, or a transformer's double / single / ... blocks.
            const groups = [];
            names.forEach((n, i) => {
                const p = prefixOf(n);
                if (!groups.length || groups[groups.length - 1].prefix !== p) groups.push({ prefix: p, idx: [] });
                groups[groups.length - 1].idx.push(i);
            });
            const dit = names.length > 30 || groups.some((g) => !["BASE", "IN", "M", "OUT"].includes(g.prefix));
            const grid = el("div", "lrm-groups");
            if (!dit) {
                const flat = el("div", "lrm-grid");
                names.forEach((n, i) => flat.append(cellOf(n, i, n === "M00" ? "MID" : n === "BASE" ? "TE" : n)));
                grid.append(flat);
            } else {
                for (const g of groups) {
                    const sec = el("div", "lrm-group");
                    const head = el("div", "lrm-group-head");
                    const label = g.prefix === "BASE" ? "Text encoder"
                        : `${(blockInfo.groups || {})[g.prefix] || g.prefix} · ${names[g.idx[0]]}–${names[g.idx[g.idx.length - 1]]}`;
                    head.append(el("span", "lrm-group-title", escapeHtml(label)));
                    if (g.idx.length > 1) {
                        const all = el("input", "lrm-cell-num lrm-group-all");
                        all.type = "number";
                        all.step = "0.1";
                        all.placeholder = "all";
                        all.title = "Set every block of this group";
                        const same = g.idx.every((i) => Math.abs(vals[i] - vals[g.idx[0]]) < 1e-9);
                        if (same) all.value = String(vals[g.idx[0]]);
                        all.addEventListener("change", () => set(g.idx, parseFloat(all.value)));
                        head.append(el("span", "lrm-spacer"), el("span", "lrm-wlabel", "all"), all);
                    }
                    sec.append(head);
                    const cells = el("div", "lrm-grid lrm-grid-dense");
                    for (const i of g.idx) {
                        const n = names[i];
                        cells.append(cellOf(n, i, n === "BASE" ? "TE" : n.slice(g.prefix.length)));
                    }
                    sec.append(cells);
                    grid.append(sec);
                }
            }
            box.append(graph.node, grid);
            return box;
        }

        editPreset(body, msg) {
            fetch("./lora-mixer/presets", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
                .then((r) => r.json())
                .then((d) => {
                    if (!d || !d.ok) {
                        if (msg) msg.textContent = (d && d.error) || "Not saved.";
                        return;
                    }
                    loadBlockInfo().then(() => Object.values(stacks).forEach((st) => st.render()));
                })
                .catch((e) => { if (msg) msg.textContent = "Not saved: " + e; });
        }

        promptBox() {
            return $(`#${this.tab}_prompt textarea`);
        }

        promptText() {
            const box = this.promptBox();
            return box ? box.value : "";
        }

        insertWords(words) {
            const box = this.promptBox();
            if (!box) return;
            let text = box.value;
            const lower = text.toLowerCase();
            const add = words.filter((w) => !lower.includes(w.toLowerCase()));
            if (!add.length) return;
            text = text.replace(/[\s,]+$/, "");
            box.value = (text ? text + ", " : "") + add.join(", ");
            fire(box);
        }
    }

    function showIf(node, on) {
        node.hidden = !on;
        if (on) node.style.removeProperty("display");
        else node.style.setProperty("display", "none", "important");
    }

    // ----------------------------------------------------------- floating

    const POS_KEY = (tab) => `lora-mixer-float-${tab}`;

    function floatToggle(tab) {
        return $(`#lora_mixer_float_${tab} input[type=checkbox]`);
    }

    function quickToggle(tab) {
        return $(`#lora_mixer_quick_${tab} input[type=checkbox]`);
    }

    // Floating window and Quicksettings are two places for one widget: ticking
    // one unticks the other.
    function exclusive(on, other) {
        if (on && on.checked && other && other.checked) other.click();
    }

    // The accordion's own checkbox, which the WebUI's inputAccordion.js adds to
    // its label; until then the hidden Gradio checkbox it mirrors. Never any
    // checkbox inside the accordion: that is the "Floating window" one.
    function enabledToggle(tab) {
        return $(`#lora_mixer_${tab}-visible-checkbox`) || $(`#lora_mixer_${tab}-checkbox input[type=checkbox]`);
    }

    function currentTab() {
        try {
            const c = get_uiCurrentTabContent();
            if (c && c.id) return c.id.replace(/^tab_/, "");
        } catch (e) { /* fall through */ }
        return "txt2img";
    }

    class FloatWindow {
        constructor(stack) {
            this.stack = stack;
            this.tab = stack.tab;
            this.node = el("div", "lrm-float");
            this.node.hidden = true;
            const head = panelHead(this, "lrm-float-head", floatToggle);
            this.body = el("div", "lrm-float-body");
            this.node.append(head, this.body);
            // Inside the Gradio container, so theme variables and fonts apply.
            (app().querySelector(".gradio-container") || document.body).append(this.node);
            this.restore();
            this.drag(head);
            new ResizeObserver(() => {
                this.node.style.setProperty("--lrm-float-h", this.node.clientHeight + "px");
                this.remember();
            }).observe(this.node);
        }

        restore() {
            let pos = null;
            try { pos = JSON.parse(localStorage.getItem(POS_KEY(this.tab)) || "null"); } catch (e) { pos = null; }
            const w = Math.min((pos && pos.w) || 480, window.innerWidth - 16);
            const h = Math.min((pos && pos.h) || 460, window.innerHeight - 16);
            const x = Math.min(Math.max((pos && pos.x) ?? window.innerWidth - w - 24, 0), window.innerWidth - 80);
            const y = Math.min(Math.max((pos && pos.y) ?? 96, 0), window.innerHeight - 48);
            Object.assign(this.node.style, { left: x + "px", top: y + "px", width: w + "px", height: h + "px" });
        }

        remember() {
            if (this.node.hidden) return;
            const r = this.node.getBoundingClientRect();
            try {
                localStorage.setItem(POS_KEY(this.tab), JSON.stringify({ x: r.left, y: r.top, w: r.width, h: r.height }));
            } catch (e) { /* storage unavailable */ }
        }

        drag(handle) {
            let sx, sy, ox, oy;
            const move = (e) => {
                const x = Math.min(Math.max(ox + e.clientX - sx, 0), window.innerWidth - 80);
                const y = Math.min(Math.max(oy + e.clientY - sy, 0), window.innerHeight - 40);
                this.node.style.left = x + "px";
                this.node.style.top = y + "px";
            };
            const up = () => {
                document.removeEventListener("pointermove", move);
                document.removeEventListener("pointerup", up);
                this.remember();
            };
            handle.addEventListener("pointerdown", (e) => {
                if (e.target.closest("button, input, label")) return;
                sx = e.clientX; sy = e.clientY;
                const r = this.node.getBoundingClientRect();
                ox = r.left; oy = r.top;
                document.addEventListener("pointermove", move);
                document.addEventListener("pointerup", up);
                e.preventDefault();
            });
        }

        // Puts the widget where the two checkboxes say: floating window,
        // under the quick settings, or the accordion.
        sync() {
            const floating = !!(floatToggle(this.tab) || {}).checked;
            const quick = !floating && !!(quickToggle(this.tab) || {}).checked;
            const mount = $(`#lora_mixer_mount_${this.tab} .lora-mixer-mount`);
            const dock = this.stack.quick;
            if (quick) dock.place();
            const want = floating ? this.body : quick && dock.node.isConnected ? dock.body : mount;
            if (want && this.stack.root.parentNode !== want) want.append(this.stack.root);
            if (mount) {
                const away = want !== mount;
                mount.classList.toggle("lrm-mount-away", away);
                mount.dataset.away = floating ? "float" : "quick";
            }
            const here = currentTab() === this.tab;
            this.node.hidden = !(floating && here);
            dock.node.hidden = !(want === dock.body && here);
            const real = enabledToggle(this.tab);
            if (real) {
                for (const p of [this, dock]) {
                    p.powerBox.checked = real.checked;
                    p.node.classList.toggle("lrm-float-disabled", !real.checked);
                }
            }
        }
    }

    // Header shared by the floating window and the Quicksettings panel: power
    // switch, title, and a button that unticks the given checkbox.
    function panelHead(owner, cls, toggle) {
        const head = el("div", cls);
        owner.title = el("span", "lrm-float-title", `LoRA Mixer · ${owner.tab}`);
        owner.power = el("label", "lrm-switch lrm-power");
        owner.powerBox = el("input");
        owner.powerBox.type = "checkbox";
        owner.powerBox.title = "LoRA Mixer on / off (same as the accordion checkbox)";
        owner.power.append(owner.powerBox, el("span", "lrm-slider"));
        owner.powerBox.addEventListener("change", () => {
            const real = enabledToggle(owner.tab);
            if (real && real.checked !== owner.powerBox.checked) real.click();
        });
        const dock = iconButton("dock", "Back into the panel");
        dock.addEventListener("click", () => {
            const t = toggle(owner.tab);
            if (t && t.checked) t.click();
        });
        head.append(owner.power, owner.title, el("span", "lrm-spacer"), dock);
        return head;
    }

    // The panel under the quick settings. It sits right after #quicksettings,
    // not inside it: Lobe Theme moves #quicksettings into its sidebar, above its
    // machine status card, so this follows it there and stays above the status;
    // and Lobe's styling of the quick settings' own fields does not reach it.
    class QuickDock {
        constructor(stack) {
            this.tab = stack.tab;
            this.node = el("div", "lrm-quick");
            this.node.hidden = true;
            this.body = el("div", "lrm-quick-body");
            this.node.append(panelHead(this, "lrm-quick-head", quickToggle), this.body);
            this.title.textContent = "LoRA Mixer";      // only the open tab's mixer is shown here
        }

        place() {
            const qs = app().querySelector("#quicksettings");
            if (!qs || !qs.parentNode) return;
            let host = app().querySelector(".lrm-quick-host");
            if (!host) host = el("div", "lrm-quick-host");
            if (qs.nextElementSibling !== host) qs.after(host);
            if (this.node.parentNode !== host) {
                host.append(this.node);
                [...host.children]           // txt2img first, whatever mounted first
                    .sort((a, b) => TABS.indexOf(a._lrmTab) - TABS.indexOf(b._lrmTab))
                    .forEach((n) => host.append(n));
            }
            this.node._lrmTab = this.tab;
        }
    }

    // ------------------------------------------------------------ send to

    // "Send to img2img / inpaint" copies the prompt box, which never holds the
    // mixer's LoRAs: copy the list along with it, and switch the mixer on there.
    // On Gradio 6 the img2img tab, and the mixer inside its closed accordion,
    // may not exist yet: switching the mixer on there opens the accordion, and
    // the list is filled in once its widget has been built.
    function sendTo(from, to) {
        const a = stacks[from];
        if (from === to || !a || !a.enabled()) return;
        const rows = a.items.filter((i) => !i.out).map((i) => ({ ...i, lbw: i.lbw ? i.lbw.slice() : null }));
        if (!rows.length) return;
        const split = a.split;
        const first = stacks[to] && stacks[to].promptBox();
        const before = first ? first.value : null;
        const started = Date.now();
        let opened = false;
        const apply = () => {
            const waited = Date.now() - started;
            if (waited > 8000) return;
            const real = enabledToggle(to);
            const b = stacks[to];
            if (!b) {
                // Not built yet: open the accordion, which mounts its contents
                // and switches the mixer on, then wait for setup() to build it.
                const wrap = $(`#lora_mixer_${to} .label-wrap`);
                if (wrap && !wrap.classList.contains("open") && !opened) {
                    opened = true;
                    wrap.click();
                }
                setup();
                return setTimeout(apply, 150);
            }
            const box = b.promptBox();
            // Let the WebUI fill in the new prompt first (or give up waiting: same prompt).
            if (box && before !== null && box.value === before && waited < 1500) return setTimeout(apply, 100);
            if (b.busy) return setTimeout(apply, 100);
            b.split = split;
            b.items = rows;
            b.change();
            if (real && !real.checked) real.click();     // its change handler takes any tags from the prompt
        };
        setTimeout(apply, 100);
    }

    // --------------------------------------------------------------- boot

    // Run fn on an element once; Gradio 6 may replace the element, and the new
    // one is bound again.
    function bindOnce(node, key, fn) {
        if (!node || node[key]) return;
        node[key] = true;
        fn(node);
    }

    // Builds the widget for every tab whose mount point exists, and binds the
    // WebUI controls it listens to. Safe to call again and again: Gradio 6 mounts
    // the img2img tab and a closed accordion's contents only when first opened,
    // and may rebuild them, so this runs at load, when elements mount and on
    // every tick (Gradio 3.41 / 4.40 have everything at load).
    function setup() {
        for (const tab of TABS) {
            const mount = $(`#lora_mixer_mount_${tab} .lora-mixer-mount`);
            let stack = stacks[tab];
            if (!stack) {
                if (!mount || !$(`#lora_mixer_state_${tab} textarea`)) continue;
                stack = new Stack(tab);
                mount.append(stack.root);
                stack.readState();
                stack.render();
                stack.quick = new QuickDock(stack);
                stack.float = new FloatWindow(stack);
                stacks[tab] = stack;
            } else if (mount && !stack.root.isConnected) {
                stack.float.sync();      // the mount point was rebuilt: move the widget into it
            }
            // Turning the mixer off hands its LoRAs to the prompt; turning it on takes them back.
            bindOnce($(`#lora_mixer_${tab}-visible-checkbox`), "_loraMixerToggle", (real) =>
                real.addEventListener("change", () => stack.convert(real.checked ? "in" : "out")));
            bindOnce(stack.promptBox(), "_loraMixerBlur", (box) =>
                box.addEventListener("blur", () => setTimeout(() => stack.absorbFromPrompt(), 50)));
            bindOnce(floatToggle(tab), "_loraMixerFloat", (ft) =>
                ft.addEventListener("change", () => { exclusive(ft, quickToggle(tab)); stack.float.sync(); }));
            bindOnce(quickToggle(tab), "_loraMixerQuick", (qt) =>
                qt.addEventListener("change", () => { exclusive(qt, floatToggle(tab)); stack.float.sync(); }));
        }
        for (const from of TABS) {
            if (!stacks[from]) continue;
            for (const kind of ["img2img", "inpaint"]) {
                bindOnce($(`#${from}_send_to_${kind}`), "_loraMixer", (btn) =>
                    btn.addEventListener("click", () => sendTo(from, "img2img"), true));
            }
        }
    }

    function tick() {
        setup();
        for (const tab of Object.keys(stacks)) {
            const s = stacks[tab];
            s.readState();          // UI defaults, other scripts
            s.float.sync();
            s.absorbFromPrompt();
        }
    }

    // Gradio 6 (reForge): react as soon as a lazily mounted tab or accordion
    // brings a mount point in, instead of waiting for the next tick.
    if (typeof onElementMounted === "function") {
        onElementMounted(".lora-mixer-mount", () => setTimeout(setup, 0));
    }
    if (typeof onUiTabChange === "function") onUiTabChange(() => setTimeout(setup, 0));

    onUiLoaded(() => {
        setup();
        Promise.all([loadCatalog(), loadBlockInfo()]).then(() => {
            Object.values(stacks).forEach((s) => s.render());
            watchFamily();
        });
        setInterval(tick, 400);
    });
})();
