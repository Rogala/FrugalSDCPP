"use strict";

// The model rules: rules.json says for each known model which text encoder and VAE it needs, its settings, and what it
// can do; the interface shows only that (user, 2026-12-25: restrict, do not warn). New models are added to the JSON,
// not to the code. The format: doc/model-rules/SCHEMA.md. A file is known by its sign (GET /api/quant/files).

const RULES = { not_image: [], models: [], encoders: [], vaes: [], controlnets: [], extras: [] };
const bySign = { models: new Map(), encoders: new Map(), vaes: new Map(), controlnets: new Map() };

const rulesReady = fetch("rules.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then((j) => {
  Object.assign(RULES, j);
  for (const kind of Object.keys(bySign))
    for (const x of RULES[kind] || []) for (const s of x.signs || []) bySign[kind].set(s, (bySign[kind].get(s) || []).concat(x));
}).catch((e) => console.error("rules.json:", e));

// The rows that a file can be: its sign, then what is inside where the sign is shared: the shape of a layer (FLUX.1 Fill
// and Canny against dev) or the first numbers of a VAE (FLUX.1 against SD 3.5: a wrong one of the same shape spoils
// the picture without an error).
const sameShape = (x, file) => Object.entries(x.shapes || {}).every(([k, v]) => String((file.shapes || {})[k]) === String(v));
const sameMark = (x, file) => x.mark.every((v, i) => Math.abs(v - file.mark[i]) < 2e-4 + Math.abs(v) * 0.01);
function candidates(kind, file) {
  let all = (bySign[kind].get(file.sign) || []).filter((x) => sameShape(x, file));
  if (all.some((x) => x.shapes)) all = all.filter((x) => x.shapes);
  if (file.mark && all.some((x) => x.mark)) {
    const same = all.filter((x) => x.mark && sameMark(x, file));
    all = same.length ? same : all.filter((x) => !x.mark);
  }
  return all;
}
const nameFits = (x, file) => !x.file_name || new RegExp(x.file_name, "i").test(String(file || "").split("/").pop());
// Turbo and full models, dev and Kontext have the same layers and shapes: only the authors' file names tell them apart. The
// first row whose name fits wins, so the narrower names stand first in rules.json.
function ruleFor(kind, file) {
  const all = candidates(kind, file);
  return all.find((x) => x.file_name && nameFits(x, file.file)) || all.find((x) => !x.file_name) || all[0] || null;
}
// A renamed file of a sign with several models: the program cannot know which one it is, the person can say it.
const ruleUnsure = (kind, file) => { const all = candidates(kind, file); 
  const says = (x) => (x.file_name && nameFits(x, file.file)) || (x.own_name && nameFits({ file_name: x.own_name }, file.file));
  return all.length > 1 && !all.some(says) ? all : [];
};
const ruleById = (kind, id) => (RULES[kind] || []).find((x) => x.id === id);

// Unknown (null) is not "no": the engine redraws and fills in for nearly every model in the same way, so IMG2IMG, Inpaint
// and Outpaint are open unless the rules close them. Reference pictures and control maps can end the engine: only a
// known yes opens those.
const ruleModes = (rule) => {
  const m = (rule && rule.modes) || {}, cn = m.controlnet || {};
  return {
    create: m.create !== false, img2img: Math.min(4, m.img2img ?? 1), edit: Math.min(4, m.edit || 0),
    inpaint: m.inpaint !== false, outpaint: m.outpaint !== false,
    video: m.video || null, // the model makes videos: { pictures, fps, step }
    cnFile: !!cn.file, cnEdit: cn.edit || [], cnBuiltIn: cn.built_in || [], cnLong: !!cn.long_lines,
  };
};
// Files only a few models need (rules: extras, models[].needs): a tokenizer.json is known by its print, connectors and the
// second model of Ideogram 4 by their sign and the authors' name.
const extraFits = (x, file) => (x.prints ? x.prints.includes(file.print) : (x.signs || []).includes(file.sign) && nameFits(x, file.file));
const isExtra = (slot, file) => RULES.extras.some((x) => x.slot === slot && extraFits(x, file));
