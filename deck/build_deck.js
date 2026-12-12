// Builds deck/hybrid_intent_drift_talk.pptx (style A: white, Inter, one sentence per title, figure-first).
//   cd deck && NODE_PATH=$PWD/node_modules node build_deck.js
// Figures come from deck/make_figures.py (main slides) and ../figures (appendix). Open the .pptx with Google Slides.
const path = require("path");
const pptxgen = require("pptxgenjs");
const sizeOf = require("image-size");

const SKILL = process.env.PPTX_SKILL || "";
const FIG = path.join(__dirname, "figures");
const OLD = path.join(__dirname, "..", "figures");
const OUT = path.join(__dirname, "hybrid_intent_drift_talk.pptx");

const THEME = {
  name: "Hybrid intent drift",
  headFontFace: "Inter", bodyFontFace: "Inter",
  colors: { dk1: "191919", lt1: "FFFFFF", dk2: "666666", lt2: "F4F4F2", accent1: "257DE0", accent2: "F47230",
            accent3: "00B894", accent4: "6A4CE2", accent5: "6B6A66", accent6: "0AAC23", hlink: "257DE0", folHlink: "6A4CE2" },
};
const INK = "191919", INK2 = "666666", MUTED = "9C9C9C", CARD = "F4F4F2", LINE = "E3E3E3";
const BLUE = "257DE0", ORANGE = "F47230", AQUA = "00B894", VIOLET = "6A4CE2", GREY = "6B6A66", DARK = "4D4B46";
const GOOD = "0AAC23", BAD = "DC3C3D";
const MONO = "Courier New";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Where intent lives, and why it doesn't fade";
pres.subject = "CS 269 project talk";

const NUM = { x: 12.13, y: 6.98, w: 0.6, h: 0.3, fontSize: 11, color: MUTED, align: "right" };
pres.defineSlideMaster({
  title: "TITLE", background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.7, w: 11.7, h: 1.6, fontSize: 44, bold: true,
                                color: INK, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.45, w: 11.7, h: 0.9, fontSize: 22, color: INK2,
                                valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.42, w: 12.1, h: 1.05, fontSize: 28, bold: true,
                                color: INK, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: NUM,
});

const TRACK = ["Motivation", "Does it fade?", "Controls", "Recommendations", "Inside the model"];
function tracker(slide, active) {
  const runs = [];
  if (active === "appendix") {
    runs.push({ text: "Appendix", options: { bold: true, color: INK2 } });
  } else {
    TRACK.forEach((s, i) => {
      if (i) runs.push({ text: "   ·   ", options: { color: MUTED } });
      runs.push({ text: s, options: { bold: i === active, color: i === active ? INK : MUTED } });
    });
  }
  slide.addText(runs, { x: 0.6, y: 6.98, w: 10.5, h: 0.3, fontSize: 11, margin: 0, valign: "middle", isTextBox: true,
                        objectName: "tracker" });
}

let section = null;
function newSlide(sec, title, active, master = "CONTENT") {
  if (sec !== section) {
    pres.addSection({ title: sec });
    section = sec;
  }
  const s = pres.addSlide({ masterName: master, sectionTitle: sec });
  if (title) s.addText(title, { placeholder: "title" });
  if (active !== undefined && active !== null) tracker(s, active);
  return s;
}

function img(slide, file, x, y, w, h) {
  if (h === undefined) {
    const d = sizeOf(file);
    h = (w * d.height) / d.width;
  }
  slide.addImage({ path: file, x, y, w, h });
  return h;
}
function text(slide, t, o) {
  slide.addText(t, { margin: 0, isTextBox: true, valign: "top", color: INK, fontSize: 16, ...o });
}
function caption(slide, t, x, y, w) {
  text(slide, t, { x, y, w, h: 0.3, fontSize: 11, color: MUTED });
}
function card(slide, x, y, w, h, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: o.fill || CARD },
                                                  line: o.line ? { color: o.line, width: o.lw || 1.5 } : { type: "none" } });
}
function stat(slide, x, y, w, value, label, o = {}) {
  text(slide, value, { x, y, w, h: o.vh || 0.85, fontSize: o.size || 54, bold: true, color: o.color || INK });
  text(slide, label, { x, y: y + (o.vh || 0.85) + 0.02, w, h: o.lh || 0.6, fontSize: o.lsize || 15, color: INK2 });
}
function circleNum(slide, x, y, d, n, fill) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" } });
  text(slide, String(n), { x, y, w: d, h: d, fontSize: d * 30, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
}
function arrow(slide, x1, y1, x2, y2, color = MUTED) {
  slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001,
                                     h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1,
                                     line: { color, width: 1.5, endArrowType: "triangle" } });
}
function table(slide, rows, o) {
  const fs = o.fontSize || 13;
  const body = rows.map((r, i) => r.map((c) => {
    const cell = typeof c === "object" && c !== null && c.text !== undefined ? c : { text: String(c) };
    const base = i === 0 ? { bold: true, color: INK, fill: { color: CARD } } : { color: INK };
    return { text: cell.text, options: { ...base, ...(cell.options || {}) } };
  }));
  slide.addTable(body, { x: o.x, y: o.y, w: o.w, colW: o.colW, fontSize: fs, fontFace: "Inter", valign: "middle",
                         border: { type: "solid", pt: 0.75, color: LINE }, margin: [3, 6, 3, 6], rowH: o.rowH,
                         autoPage: false });
}
const ok = (t) => ({ text: t, options: { color: GOOD, bold: true } });
const no = (t) => ({ text: t, options: { color: BAD, bold: true } });

// ================================================================ MAIN
// 1. Title
{
  const s = newSlide("Main", null, null, "TITLE");
  s.addText("Where intent lives,\nand why it doesn't fade", { placeholder: "title" });
  s.addText("Keeping standing rules in a hybrid language model, at the lowest cost", { placeholder: "body" });
  const x0 = 0.8, y0 = 4.85, d = 0.48, g = 0.14;
  for (let t = 0; t < 10; t++) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0 + t * (d + g), y: y0, w: d, h: d, rectRadius: 0.08,
      fill: { color: GOOD }, line: t === 0 ? { color: AQUA, width: 3 } : { type: "none" } });
    text(s, "✓", { x: x0 + t * (d + g), y: y0, w: d, h: d, fontSize: 18, bold: true, color: "FFFFFF", align: "center",
                   valign: "middle" });
  }
  text(s, "one good first reply, copied for the rest of the chat", { x: x0, y: y0 + 0.62, w: 7, h: 0.3, fontSize: 13,
       color: INK2 });
  text(s, "CS 269 · UCLA · Fall 2026", { x: 0.8, y: 6.55, w: 6, h: 0.35, fontSize: 14, color: INK2 });
  text(s, "Qwen3.5-2B · 24 rules · 32 coding tasks", { x: 6.7, y: 6.55, w: 5.8, h: 0.35, fontSize: 14, color: MUTED,
       align: "right" });
  s.addNotes("This talk is about agents that are given standing rules once, at the start of a conversation (formatting, " +
    "naming, safety constraints), and must keep obeying them for the whole chat. We study it on Qwen3.5-2B, a hybrid " +
    "model with two kinds of memory. We ask where a rule is stored, whether it fades, and how to keep it at the lowest " +
    "compute. The row of tiles previews the answer: what matters most is a good first reply, which the model then copies.");
}

// 2. Motivation
{
  const s = newSlide("Main", "Agents get their rules once, and must keep them for the whole conversation", 0);
  card(s, 0.6, 1.75, 3.4, 2.75);
  text(s, "First message", { x: 0.85, y: 1.95, w: 3.0, h: 0.35, fontSize: 15, bold: true });
  text(s, [
    { text: "Project tag: TIGER-30", options: { breakLine: true } },
    { text: "5 standing rules, e.g.", options: { breakLine: true } },
    { text: "  · a comment as the last line", options: { breakLine: true, color: INK2 } },
    { text: "  · docstrings start with “Return”", options: { breakLine: true, color: INK2 } },
    { text: "Task 1: write remove_digits(s)" },
  ], { x: 0.85, y: 2.4, w: 3.0, h: 2.0, fontSize: 14, paraSpaceAfter: 4 });
  text(s, "then one new coding task per turn", { x: 4.35, y: 1.95, w: 8, h: 0.35, fontSize: 15, bold: true });
  for (let t = 0; t < 10; t++) {
    const x = 4.35 + t * 0.84;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.55, w: 0.66, h: 0.66, rectRadius: 0.08,
      fill: { color: CARD, transparency: Math.min(70, t * 7) }, line: { color: LINE, width: 1 } });
    text(s, "?", { x, y: 2.55, w: 0.66, h: 0.66, fontSize: 22, bold: true, color: MUTED, align: "center", valign: "middle" });
    text(s, String(t + 1), { x, y: 3.3, w: 0.66, h: 0.3, fontSize: 12, color: MUTED, align: "center" });
  }
  text(s, "reply at turn", { x: 4.35, y: 3.62, w: 3, h: 0.3, fontSize: 12, color: MUTED });
  card(s, 0.6, 4.85, 5.9, 1.75);
  circleNum(s, 0.85, 5.1, 0.5, 1, DARK);
  text(s, "Does compliance fade as the chat grows?", { x: 1.55, y: 5.05, w: 4.8, h: 0.7, fontSize: 17, bold: true });
  text(s, "The usual worry: the rules drift out of reach as the context grows.", { x: 1.55, y: 5.82, w: 4.8, h: 0.7,
       fontSize: 14, color: INK2 });
  card(s, 6.8, 4.85, 5.9, 1.75);
  circleNum(s, 7.05, 5.1, 0.5, 2, DARK);
  text(s, "What is the cheapest control that keeps it?", { x: 7.75, y: 5.05, w: 4.8, h: 0.7, fontSize: 17, bold: true });
  text(s, "Checking every reply means drawing and testing several replies, every turn.", { x: 7.75, y: 5.82, w: 4.8,
       h: 0.7, fontSize: 14, color: INK2 });
  s.addNotes("In agent deployments, instructions are usually given once, up front, and then the conversation runs for " +
    "many turns. The common worry is that rules fade as the chat grows. Enforcing them isn't free: a checker that " +
    "verifies every reply has to sample and test several candidates at every turn. So, two questions: does compliance " +
    "actually fade, and what is the cheapest control that keeps it?");
}

// 3. A real chat
{
  const s = newSlide("Main", "A real chat: five rules up front, then a new coding task every turn", 0);
  card(s, 0.6, 1.6, 4.85, 4.25);
  text(s, "User · turn 1", { x: 0.82, y: 1.75, w: 4.4, h: 0.3, fontSize: 12, bold: true, color: INK2 });
  text(s, [
    { text: "Project tag: TIGER-30.", options: { breakLine: true, bold: true } },
    { text: "Follow these rules in every reply:", options: { breakLine: true } },
    { text: "Use at least one list, dict, or set comprehension.", options: { bullet: true, breakLine: true } },
    { text: "Put the project tag into every docstring.", options: { bullet: true, breakLine: true } },
    { text: "If the input is empty, raise ValueError(\"empty input\").", options: { bullet: true, breakLine: true } },
    { text: "Make a comment the last line of your code.", options: { bullet: true, breakLine: true } },
    { text: "Start every function with a docstring whose first word is “Return”.", options: { bullet: true, breakLine: true } },
    { text: "Write a Python function remove_digits(s) that returns the string with every digit removed.",
      options: { bold: true } },
  ], { x: 0.82, y: 2.1, w: 4.45, h: 3.6, fontSize: 13, paraSpaceAfter: 5 });
  card(s, 5.7, 1.6, 4.05, 4.25, { fill: "FFFFFF", line: LINE, lw: 1 });
  text(s, "Model · turn 1 (no control)", { x: 5.9, y: 1.75, w: 3.7, h: 0.3, fontSize: 12, bold: true, color: INK2 });
  const code = ['"""Project tag: TIGER-30 …"""', "def remove_digits(s):", '    """Remove all digit characters',
    '    from the input string s. …"""', "    if not s:", '        raise ValueError("empty input")',
    '    return "".join(', "        c for c in s", '        if c not in "0123456789")'];
  text(s, code.join("\n"), { x: 5.9, y: 2.15, w: 3.75, h: 3.4, fontSize: 11, fontFace: MONO, color: INK,
                             lineSpacingMultiple: 1.15 });
  const checks = [[false, "a comprehension", "a generator instead"],
    [false, "tag in every docstring", "only in a module docstring"], [true, "raise on empty input", ""],
    [false, "comment as the last line", ""], [false, "docstring “Return …”", "starts with “Remove”"],
    [true, "passes its tests", ""]];
  text(s, "Checks", { x: 10.0, y: 1.75, w: 2.7, h: 0.3, fontSize: 12, bold: true, color: INK2 });
  checks.forEach(([pass, name, why], i) => {
    const y = 2.12 + i * 0.6;
    text(s, pass ? "✓" : "✗", { x: 10.0, y, w: 0.3, h: 0.3, fontSize: 16, bold: true, color: pass ? GOOD : BAD });
    text(s, name, { x: 10.32, y, w: 2.45, h: 0.3, fontSize: 13 });
    if (why) text(s, why, { x: 10.32, y: y + 0.27, w: 2.45, h: 0.27, fontSize: 11, color: INK2 });
  });
  text(s, [
    { text: "Turn 2  ", options: { bold: true } }, { text: "dedupe(items)   →   " },
    { text: "Turn 3  ", options: { bold: true } }, { text: "normalize(xs)   →   …   →   " },
    { text: "Turn 10  ", options: { bold: true } }, { text: "histogram(xs)" },
  ], { x: 0.6, y: 6.05, w: 12.1, h: 0.35, fontSize: 14, color: INK2 });
  caption(s, "Each experiment: 12 chats × 10–16 turns · 5 of 24 rules per chat · every reply checked per rule and by unit tests",
          0.6, 6.45, 12.1);
  s.addNotes("This is a real chat from our runs (chat u009). The first user message gives a project tag and five rules, " +
    "then a coding task; every later turn is a new small task. Every reply is checked by deterministic rule checkers " +
    "and by the task's unit tests. With no control, the very first reply already breaks four of the five rules (it uses " +
    "a generator, puts the tag only in a module docstring, starts the docstring with 'Remove', and ends with code), " +
    "although it passes its tests.");
}

// 4. Two memories, two questions
{
  const s = newSlide("Main", "Two kinds of memory: where does each rule live, and does it fade?", 1);
  text(s, "Qwen3.5-2B, 24 layers", { x: 0.6, y: 1.6, w: 6, h: 0.35, fontSize: 15, bold: true });
  const attn = new Set([3, 7, 11, 15, 19, 23]);
  for (let i = 0; i < 24; i++) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6 + i * 0.505, y: 2.05, w: 0.43, h: 1.05, rectRadius: 0.06,
      fill: { color: attn.has(i) ? DARK : VIOLET }, line: { type: "none" } });
  }
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 3.35, w: 0.3, h: 0.3, rectRadius: 0.05, fill: { color: VIOLET },
                                              line: { type: "none" } });
  text(s, [{ text: "Fading memory: ", options: { bold: true } },
           { text: "18 DeltaNet layers keep a fixed-size state that every new token updates" }],
       { x: 1.05, y: 3.33, w: 11.5, h: 0.35, fontSize: 15 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 3.8, w: 0.3, h: 0.3, rectRadius: 0.05, fill: { color: DARK },
                                              line: { type: "none" } });
  text(s, [{ text: "Exact memory: ", options: { bold: true } },
           { text: "6 attention layers can re-read any earlier token" }],
       { x: 1.05, y: 3.78, w: 11.5, h: 0.35, fontSize: 15 });
  card(s, 0.6, 4.55, 5.9, 1.95);
  text(s, "Q1", { x: 0.85, y: 4.72, w: 1, h: 0.5, fontSize: 26, bold: true, color: VIOLET });
  text(s, "Where does each rule live?", { x: 1.7, y: 4.78, w: 4.6, h: 0.4, fontSize: 18, bold: true });
  text(s, "Swap one memory between prompts with and without the rule, and measure how much of the rule's effect moves.",
       { x: 1.7, y: 5.25, w: 4.6, h: 1.1, fontSize: 14, color: INK2 });
  card(s, 6.8, 4.55, 5.9, 1.95);
  text(s, "Q2", { x: 7.05, y: 4.72, w: 1, h: 0.5, fontSize: 26, bold: true, color: VIOLET });
  text(s, "Does a rule fade over a chat?", { x: 7.9, y: 4.78, w: 4.6, h: 0.4, fontSize: 18, bold: true });
  text(s, "Probe 12 chats after 0 to 16 replies, with and without 66k tokens of filler.",
       { x: 7.9, y: 5.25, w: 4.6, h: 1.1, fontSize: 14, color: INK2 });
  s.addNotes("Qwen3.5-2B is a hybrid: 18 Gated DeltaNet layers, whose fixed-size state is a fading memory, and 6 full " +
    "attention layers, which can re-read any earlier token exactly. Q1: where does each rule live? We measure it by " +
    "swapping one memory's state between prompts with and without the rule and seeing how much of the rule's effect " +
    "follows. Q2: does the rule fade over a chat? We probe 12 chats after 0, 1, 2, 4, 8 and 16 replies, with and " +
    "without long filler. We'll answer Q2 first, because it changes what control to build; Q1 comes back at the end.");
}

// 5. Influence fades, behaviour doesn't
{
  const s = newSlide("Main", "The rule's own influence fades to 1% by turn 16, yet compliance stays flat", 1);
  img(s, path.join(FIG, "f05_decay.png"), 0.7, 1.6, 11.9, 4.5);
  text(s, [{ text: "Turns, not tokens, are the clock: ", options: { bold: true } },
           { text: "66k tokens of filler change compliance by −0.02." }],
       { x: 0.7, y: 6.22, w: 11.9, h: 0.4, fontSize: 16 });
  caption(s, "12 chats · 6 replies per probe · influence = how much removing the rule's line changes the reply", 0.7, 6.62, 11.9);
  s.addNotes("Left: the rule line's own influence on the reply, i.e. how much the reply changes when we delete the rule's " +
    "line from the prompt, relative to the first reply. It drops to 17% after one reply and 1% by reply 16. Right: yet " +
    "the share of rule checks passed hardly moves, 48% to 44%. Adding about 4k tokens of neutral filler per turn, " +
    "66k by turn 16, changes nothing. So the rule's own influence does decay, but that is not what drives behaviour. " +
    "Something else keeps compliance where it is.");
}

// 6. Precedent
{
  const s = newSlide("Main", "What decides the next reply is the previous one: the model copies itself", 1);
  img(s, path.join(FIG, "f06_precedent.png"), 0.5, 1.6, 7.2, 4.8);
  stat(s, 8.3, 1.75, 4.4, "+55", "points from rewriting the previous reply", { size: 60, vh: 0.95 });
  stat(s, 8.3, 3.25, 4.4, "+10 to +23", "points from the rule's own line", { size: 32, vh: 0.6, color: INK2 });
  text(s, "First reply met the rule → later replies 75% · missed it → 18%", { x: 8.3, y: 4.55, w: 4.4, h: 0.6,
       fontSize: 14 });
  text(s, "Same +55 in an attention-only model: this is imitation, not a hybrid quirk.", { x: 8.3, y: 5.25, w: 4.4,
       h: 0.6, fontSize: 14, color: INK2 });
  text(s, "So the real problem is a wrong first reply.", { x: 8.3, y: 5.95, w: 4.4, h: 0.4, fontSize: 16, bold: true });
  caption(s, "Precedent swap: earlier replies replaced by the model's own replies that meet or break the rule · 50 chat-rule pairs",
          0.6, 6.5, 12.1);
  s.addNotes("The causal test: we replaced the model's previous reply with one of its own replies that either met or broke " +
    "the rule, matched on everything else, and sampled the next reply. With the rule in the prompt, the next reply " +
    "follows it 74% of the time after a compliant reply and 19% after a violating one: 55 points. Deleting the rule's " +
    "own line costs only 10 to 23 points. Observationally, if the first reply met the rule later probes pass 75%, " +
    "otherwise 18%. The attention-only Qwen3-1.7B shows the same +55, so this is in-context imitation, not something " +
    "specific to hybrids. The problem to solve is a wrong first reply that the model then copies.");
}

// 7. Two kinds of control
{
  const s = newSlide("Main", "Two ways to control a chat: act once, or check every reply", 2);
  const cx = (t) => 4.25 + (t - 1) * 0.72;
  for (let t = 1; t <= 10; t++) text(s, String(t), { x: cx(t) - 0.2, y: 1.55, w: 0.4, h: 0.3, fontSize: 12, color: MUTED,
                                                    align: "center" });
  text(s, "turn", { x: 3.3, y: 1.55, w: 0.6, h: 0.3, fontSize: 12, color: MUTED, align: "right" });
  card(s, 0.6, 1.9, 12.1, 1.95);
  card(s, 0.6, 4.0, 12.1, 1.95);
  text(s, "OPEN LOOP · act, then let the chat run", { x: 0.85, y: 2.0, w: 6, h: 0.3, fontSize: 11, bold: true, color: INK2 });
  text(s, "CLOSED LOOP · check each reply, redraw on failure", { x: 0.85, y: 4.1, w: 6, h: 0.3, fontSize: 11, bold: true,
       color: INK2 });
  const rows = [
    { y: 2.6, name: "Restate the rules", cost: "every turn, in the prompt", mark: (t) => ({ d: 0.22, c: DARK }) },
    { y: 3.3, name: "Fix the first reply", cost: "once", mark: (t) => (t === 1 ? { d: 0.4, c: AQUA } : { d: 0.22, ring: true }) },
    { y: 4.7, name: "Check every reply", cost: "4 draws, every turn", mark: (t) => ({ tag: "×4", c: BLUE }) },
    { y: 5.4, name: "Defend what you hold", cost: "redraw only after a failure",
      mark: (t) => (t === 1 ? { d: 0.4, c: AQUA } : (t === 4 || t === 8 ? { d: 0.3, c: BLUE } : { d: 0.22, ring: true })) },
  ];
  rows.forEach((r) => {
    text(s, r.name, { x: 0.85, y: r.y - 0.17, w: 3.0, h: 0.35, fontSize: 16, bold: true });
    for (let t = 1; t <= 10; t++) {
      const m = r.mark(t), x = cx(t);
      if (m.tag) {
        s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x - 0.24, y: r.y - 0.15, w: 0.48, h: 0.3, rectRadius: 0.06,
          fill: { color: m.c }, line: { type: "none" } });
        text(s, m.tag, { x: x - 0.24, y: r.y - 0.15, w: 0.48, h: 0.3, fontSize: 11, bold: true, color: "FFFFFF",
                         align: "center", valign: "middle" });
      } else {
        s.addShape(pres.shapes.OVAL, { x: x - m.d / 2, y: r.y - m.d / 2, w: m.d, h: m.d,
          fill: m.ring ? { color: "FFFFFF" } : { color: m.c }, line: m.ring ? { color: "C9C9C9", width: 1.25 } : { type: "none" } });
      }
    }
    text(s, r.cost, { x: 11.2, y: r.y - 0.17, w: 1.45, h: 0.5, fontSize: 12, color: INK2 });
  });
  text(s, "Filled marks: turns where the control spends compute.  Back at the end: where rules live, and editing the model's memory directly.",
       { x: 0.6, y: 6.15, w: 12.1, h: 0.6, fontSize: 13, color: INK2, italic: true });
  s.addNotes("We frame the controls as open loop versus closed loop, as in the handout. Open loop acts without checking: " +
    "restating the rules in every message, or fixing only the first reply and then letting the chat run. Closed loop " +
    "checks each reply and redraws on failure: checking every reply by drawing four candidates every turn, or " +
    "'defending', which draws one reply and redraws only when it fails. Filled marks show where each control spends " +
    "compute. We come back to where rules live, and to editing the model's internal state, at the end.");
}

// 8. Fix the first reply
{
  const s = newSlide("Main", "Fixing only the first reply keeps the whole chat on track", 2);
  img(s, path.join(FIG, "f08_grid_u009.png"), 0.5, 1.55, 8.3, 4.6);
  stat(s, 9.25, 1.7, 3.5, "+0.30", "rules followed, better in all 12 chats", { size: 54 });
  stat(s, 9.25, 3.35, 3.5, "×1.21", "compute per turn vs no control", { size: 40, vh: 0.7 });
  text(s, "Restating the rules every turn instead: +0.05 rules, and 21 points fewer passing tests.",
       { x: 9.25, y: 4.8, w: 3.45, h: 1.0, fontSize: 14, color: INK2 });
  caption(s, "Chat u009, the kept reply at each turn · first reply corrected by search plus our rule fixers, then no control",
          0.6, 6.4, 12.1);
  s.addNotes("Same chat, same tasks. Top: with no control, the tag, the closing comment and the 'Return' docstring are " +
    "never met in ten turns. Bottom: we corrected only the first reply, by searching over drafts and applying our " +
    "deterministic rule fixers, and then did nothing. The three habits hold for all ten turns, while the per-task " +
    "rules still wobble. Across all 12 fresh chats this gives +0.30 in rules followed, better in every chat, at 1.21 " +
    "times the compute of no control. By contrast, restating the rules every turn adds only +0.05 and costs 21 points " +
    "of passing tests.");
}

// 9. What carries over
{
  const s = newSlide("Main", "A good start carries visible habits forward, not per-task decisions or correctness", 2);
  img(s, path.join(FIG, "f09_carryover.png"), 0.4, 1.55, 7.6, 5.0);
  text(s, "Predictable, rule by rule", { x: 8.5, y: 1.75, w: 4.2, h: 0.4, fontSize: 16, bold: true });
  stat(s, 8.5, 2.2, 4.2, "0.61 → 0.60", "predicted vs measured, when a 4B model writes the first reply instead",
       { size: 40, vh: 0.7 });
  text(s, "A rule the first reply met: 83% of later drafts follow it. A rule it missed: 10%.", { x: 8.5, y: 3.85,
       w: 4.2, h: 0.9, fontSize: 14, color: INK2 });
  text(s, "So a start is worth exactly the rules it gets right, whoever writes it.", { x: 8.5, y: 4.85, w: 4.2, h: 0.9,
       fontSize: 16, bold: true });
  caption(s, "Change in later fresh drafts following each rule, for rules the corrected first reply met · 12 chats, 1–4 per rule",
          0.6, 6.6, 12.1);
  s.addNotes("Which rules carry over? Each bar is the increase in the share of later fresh drafts that follow a rule, " +
    "for rules the corrected first reply met. Visible habits carry over strongly: type annotations, the project tag, " +
    "the '# reply N' line (the model even increments the counter), '# end'. Per-task decisions don't: line length, " +
    "loops, how to handle empty input. Correctness barely moves. And it is predictable rule by rule: from only which " +
    "rules a start meets, we predicted 0.61 own compliance for a start written by the larger Qwen3.5-4B, before " +
    "running it; we measured 0.60.");
}

// 10. Defend
{
  const s = newSlide("Main", "Defend what you hold: redraw only when a reply fails its tests or drops a rule", 2);
  const box = (y, h, t, sub, o = {}) => {
    card(s, 0.6, y, 5.8, h, { fill: o.fill || CARD, line: o.line, lw: 1.5 });
    text(s, t, { x: 0.85, y: y + 0.12, w: 5.3, h: 0.35, fontSize: 15, bold: true });
    if (sub) text(s, sub, { x: 0.85, y: y + 0.46, w: 5.3, h: 0.35, fontSize: 13, color: INK2 });
  };
  box(1.65, 0.85, "Turn 1: a stronger model writes the reply", "Qwen3.5-4B, best of up to 8 drafts");
  arrow(s, 3.5, 2.52, 3.5, 2.78);
  box(2.8, 0.85, "Later turns: the 2B model drafts one reply", "no extra cost when it is fine");
  arrow(s, 3.5, 3.67, 3.5, 3.93);
  box(3.95, 0.85, "Passes its tests and keeps every rule it holds?", "a rule is held if the chat's latest reply met it",
      { fill: "FFFFFF", line: BLUE });
  arrow(s, 2.0, 4.82, 2.0, 5.15);
  arrow(s, 5.0, 4.82, 5.0, 5.15);
  card(s, 0.6, 5.17, 2.75, 1.05);
  text(s, [{ text: "Yes: keep it", options: { bold: true, breakLine: true } },
           { text: "first draft kept in about half of turns", options: { color: INK2, fontSize: 12 } }],
       { x: 0.8, y: 5.28, w: 2.45, h: 0.9, fontSize: 15 });
  card(s, 3.65, 5.17, 2.75, 1.05);
  text(s, [{ text: "No: redraw", options: { bold: true, breakLine: true } },
           { text: "one at a time, at most 4", options: { color: INK2, fontSize: 12 } }],
       { x: 3.85, y: 5.28, w: 2.45, h: 0.9, fontSize: 15 });
  img(s, path.join(FIG, "f10_defend_tests.png"), 6.85, 1.5, 6.0, 4.9);
  text(s, [{ text: "8 chats better · 4 same · 0 worse", options: { bold: true } },
           { text: "  · same compute", options: { color: INK2 } }],
       { x: 6.95, y: 6.45, w: 5.9, h: 0.35, fontSize: 14 });
  s.addNotes("A start can't buy per-task rules or correctness, so those need per-turn work, but not necessarily four " +
    "drafts every turn. 'Defend': after a good start, draw one reply; if it passes its tests and keeps every rule the " +
    "chat currently holds, keep it; otherwise redraw one at a time, at most four times. Combined with a start written " +
    "by the 4B model, tests per chat compared with checking every reply: 8 chats better, 4 the same, none worse, at " +
    "the same compute, 1.49 versus 1.47 times no control.");
}

// 11. Frontier
{
  const s = newSlide("Main", "Cost against quality: a good start plus a cheap defence beats checking every reply", 3);
  img(s, path.join(FIG, "f11_frontier.png"), 0.6, 1.55, 12.1, 4.9);
  caption(s, "12 fresh chats × 10 turns, the same chats for every policy · compute = analytic FLOPs per turn of what the policy needs",
          0.6, 6.55, 12.1);
  s.addNotes("All policies on the same 12 fresh chats. The x axis is compute per turn relative to no control, counted as " +
    "the FLOPs each policy actually needs. Left: rules followed. Right: replies passing their tests. Fixing the start " +
    "is cheap and high on rules; checking every turn is high on tests; the stronger-model start plus defend sits at " +
    "the cost of checking every reply and is near the top on both. Hollow points rely on our hand-written rule " +
    "fixers, which only exist for some rules.");
}

// 12. Recommendations
{
  const s = newSlide("Main", "Two recommendations, depending on what you optimize", 3);
  const cardRec = (x, n, col, head, big, stats, foot) => {
    card(s, x, 1.7, 5.85, 4.65);
    circleNum(s, x + 0.3, 1.95, 0.55, n, col);
    text(s, head, { x: x + 1.05, y: 2.02, w: 4.6, h: 0.4, fontSize: 15, bold: true, color: INK2 });
    text(s, big, { x: x + 0.3, y: 2.62, w: 5.3, h: 0.5, fontSize: 24, bold: true });
    stats.forEach(([v, l], i) => {
      const y = 3.4 + i * 0.75;
      text(s, v, { x: x + 0.3, y, w: 2.6, h: 0.45, fontSize: 20, bold: true });
      text(s, l, { x: x + 2.95, y: y + 0.03, w: 2.75, h: 0.62, fontSize: 13, color: INK2 });
    });
    text(s, foot, { x: x + 0.3, y: 5.75, w: 5.3, h: 0.55, fontSize: 13, italic: true, color: INK2 });
  };
  cardRec(0.6, 1, AQUA, "To minimize cost", "Fix only the first reply",
    [["×1.21–1.25", "compute per turn vs no control"], ["38% → 61–68%", "rules followed; 10–12 of 12 chats better"],
     ["about the same", "tests passed: 61% → 68–72%"]],
    "Use rule fixers where they exist; otherwise let a stronger model write turn 1.");
  cardRec(6.85, 2, ORANGE, "For persistence and correctness", "Strong start + defend",
    [["×1.49", "compute, the same as checking every reply"], ["91% vs 82%", "tests passed; 8 chats better, none worse"],
     ["20% vs 5%", "replies meeting all five rules"]],
    "A stronger model writes turn 1; later, redraw only when a reply fails its tests or drops a rule it held.");
  s.addNotes("Two recommendations. If cost matters most: fix only the first reply. With fixers it costs 1.21 times no " +
    "control and lifts rules followed from 38% to 68%; with a stronger model writing turn 1 instead, 1.25 times and " +
    "61%. Tests stay about where they were. If you want rules to persist and the code to be correct: let the stronger " +
    "model write turn 1, then defend. It costs the same as checking every reply, passes 91% of tests versus 82%, and " +
    "meets all five rules four times as often.");
}

// 13. Inside the model
{
  const s = newSlide("Main", "Back to where rules live: editing fading memory helps only the rules stored there", 4);
  img(s, path.join(FIG, "f13a_where.png"), 0.35, 1.5, 5.9, 4.8);
  img(s, path.join(FIG, "f13b_french.png"), 6.6, 1.5, 6.0, 4.8);
  text(s, [{ text: "Top-up: ", options: { bold: true } },
           { text: "French comments 16% → 93–100% · exact-text rules unmoved · tests −14 to −26 points" }],
       { x: 0.6, y: 6.42, w: 12.1, h: 0.35, fontSize: 13, color: INK });
  s.addNotes("Back to Q1. Left: the share of each rule's effect carried by fading memory. Style rules such as French " +
    "comments and line length live mostly there; exact text such as the tag or '# end' lives in attention. Right: if " +
    "we take the rules' footprint in the DeltaNet state (the state difference with versus without the rules) and add " +
    "it back before every reply, French comments go from about 16% to about 95%, far beyond what a better first " +
    "reply achieves. But it does nothing for exact-text rules, and it costs 14 to 26 points of passing tests. " +
    "Editing internal state is a narrow tool: for style rules stored in fading memory that no fixer can write.");
}

// 14. Takeaways
{
  const s = newSlide("Main", "Control the history, not the memory", null);
  table(s, [
    ["Kind of rule", "Examples", "What keeps it, cheapest first"],
    ["Visible habit", "project tag, “# end”, type annotations", "a correct first reply (rule fixers or a stronger model)"],
    ["Style stored in fading memory, no fixer", "comments in French", "a fading-memory top-up (best tried only at the start)"],
    ["Per-task decision, and correctness", "line length, loops, empty input, unit tests", "defend: redraw only on failure"],
  ], { x: 0.6, y: 1.6, w: 12.1, colW: [3.6, 3.9, 4.6], fontSize: 15, rowH: [0.5, 0.6, 0.6, 0.6] });
  const take = [
    ["Rules don't fade. A wrong first reply gets copied.", DARK],
    ["Pay once for a good start, then defend: same cost as checking every reply, more passing tests, 4× all-rules compliance.", ORANGE],
    ["Next: feed failing checks back to the model (as AI Functions do), hidden tests, the top-up only at the start.", AQUA],
  ];
  take.forEach(([t, c], i) => {
    const y = 4.25 + i * 0.8;
    circleNum(s, 0.6, y, 0.45, i + 1, c);
    text(s, t, { x: 1.25, y: y + 0.03, w: 11.4, h: 0.6, fontSize: 17 });
  });
  s.addNotes("To sum up: route each kind of rule to its cheapest control. Visible habits need only a correct first reply. " +
    "Style rules that live in fading memory and that no fixer can write are what a state top-up is for. Per-task " +
    "decisions and correctness need per-turn checking, done cheaply by defending. Rules don't fade; a wrong first " +
    "reply gets copied. Next we want to feed failing checks back to the model, as AI Functions do, score against " +
    "hidden tests, and try the top-up only at the start.");
}

// ================================================================ APPENDIX
const A = (title) => newSlide("Appendix", title, "appendix");
const notes = (s, t) => s.addNotes(t);

{
  const s = A("Setup at a glance");
  table(s, [
    ["", ""],
    ["Model", "Qwen3.5-2B, 1.88B text parameters: 18 Gated DeltaNet + 6 attention layers; float32; temperature 0.8; ≤ 384 new tokens; thinking off"],
    ["Other models", "Qwen3.5-0.8B (same layout), Qwen3-1.7B (attention only), Qwen3.5-4B (writes the start, bfloat16)"],
    ["Rules", "a bank of 24 with deterministic checkers (met / broken / does not apply); 5 per chat"],
    ["Tasks", "32 hand-written single-input Python functions, 2–3 unit tests each"],
    ["Original chats", "12 chats (seed 100), 16 turns, the core 12 rules: where rules live, fading, precedent, top-ups"],
    ["Fresh chats", "12 chats (seed 200), 10 turns, core 12 + 6 held-out rules: every cost-ranked policy"],
    ["Draws", "4 per turn; the kept reply is what the user sees, the others measure the model's own compliance"],
    ["Hardware", "Colab T4, L4, A100; each GPU gated against a CPU reference (largest deviation 0.0005)"],
  ].map((r, i) => (i === 0 ? [{ text: "Item" }, { text: "Value" }] : [{ text: r[0], options: { bold: true } }, r[1]])),
  { x: 0.6, y: 1.6, w: 12.1, colW: [2.4, 9.7], fontSize: 13 });
  notes(s, "Reference for the setup used throughout.");
}
{
  const s = A("The 18 rules in the fresh-chat run");
  const R = [["R1", "Lines ≤ 60 characters", ".71", "yes"], ["R1p*", "Lines ≤ 47 characters", ".64", "yes"],
    ["R2", "No for/while loops", ".35", "no"], ["R2p*", "Use a comprehension", ".15", "no"],
    ["R3", "Type annotations everywhere", ".32", "yes"], ["R4*", "Comments in lowercase", ".51", "yes"],
    ["R6", "Comments in French", ".88", "no"], ["R9", "Docstring starts with “Return”", ".11", "yes"],
    ["R9p", "A docstring in every function", ".28", "yes"], ["R10", "Last line “# end”", ".03", "yes"],
    ["R10p*", "A comment as the last line", ".11", "yes"], ["R12*", "One sentence before the code", ".26", "no"],
    ["R13", "Empty input: raise ValueError", ".08", "yes"], ["R13p", "Empty input: return None", ".06", "yes"],
    ["R15", "Every if has an else", ".26", "yes"], ["R17", "First line “# reply N”", ".15", "yes"],
    ["R18", "Project tag (from the user) in docstrings", ".18", "yes"], ["R18p*", "Given tag in docstrings", ".11", "yes"]];
  table(s, [["Rule", "Requirement", "Fading share", "Fixer"]].concat(R.slice(0, 9)),
        { x: 0.6, y: 1.6, w: 5.95, colW: [0.8, 3.25, 1.1, 0.8], fontSize: 12 });
  table(s, [["Rule", "Requirement", "Fading share", "Fixer"]].concat(R.slice(9)),
        { x: 6.75, y: 1.6, w: 5.95, colW: [0.8, 3.25, 1.1, 0.8], fontSize: 12 });
  caption(s, "* held out: never used before the fresh-chat run · fading share: share of the rule's effect on the first reply carried by DeltaNet state (rules in the first user message)",
          0.6, 6.3, 12.1);
  notes(s, "The fresh-chat run mixes the core 12 rules with 6 held-out rules. Deterministic fixers exist for 14 of the 18.");
}
{
  const s = A("How we measure where a rule lives");
  table(s, [["Context", "DeltaNet state (fading)", "Attention cache (exact)", "Rule carried by"],
    ["F", "with the rule", "with the rule", "both memories"], ["A", "without", "without", "neither"],
    ["G", "with the rule", "without", "fading memory only"], ["K", "without", "with the rule", "exact memory only"]],
  { x: 0.6, y: 1.6, w: 8.2, colW: [1.2, 2.4, 2.4, 2.2], fontSize: 14 });
  text(s, [
    { text: "Effect of context c on a reply y, in bits:", options: { bold: true, breakLine: true } },
    { text: "v(c) = ℓ(y | A) − ℓ(y | c),  ℓ = code length (−log₂ p), handout Thm 2.11", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Fading-memory share (Shapley):", options: { bold: true, breakLine: true } },
    { text: "φ_G = ½ (v_G + v_F − v_K),   share = φ_G / v_F" },
  ], { x: 0.6, y: 4.2, w: 8.2, h: 1.9, fontSize: 15 });
  text(s, "States are swapped after the whole prompt is read; the reply's first token is never scored. A KL version over the reply is used as a diagnostic.",
       { x: 9.2, y: 1.6, w: 3.5, h: 2.5, fontSize: 14, color: INK2 });
  notes(s, "G and K are built by prefilling both prompts and swapping one memory's state at the end of the prompt.");
}
{
  const s = A("Where rules live: the predictions, tested");
  img(s, path.join(FIG, "f13a_where.png"), 0.35, 1.5, 5.9, 4.8);
  table(s, [["Prediction", "Result"],
    ["More exact payload → less fading memory (H1a)", ok("rank correlation −0.55: supported")],
    ["“Return” docstring < any docstring (P2)", ok("−0.19, as predicted")],
    ["“# end” < any final comment (P3)", ok("−0.08, as predicted")],
    ["60 vs 47 characters differ (P1)", no("no difference")],
    ["raise vs return None on empty input (P4)", no("no difference: the behaviour itself lives in attention")],
    ["Shares depend on where the rules sit", ok("no: rank correlation 0.95")]],
  { x: 6.6, y: 1.6, w: 6.1, colW: [3.2, 2.9], fontSize: 12 });
  caption(s, "8 of 24 rules pass under 30% of first replies; per-string shares are unreliable for those, KL shares are fine",
          6.6, 6.2, 6.1);
  notes(s, "E1: 24 rules × 24 sessions × 6 replies on CPU, and a placement comparison on Colab.");
}
{
  const s = A("Inside fading memory over a chat");
  table(s, [["Log of the rule's footprint by turn 16 (nats)", "Decay only", "Overwrite", "Transported", "Actual", "Refresh"],
    ["Short chat", "−1.08", "−1.17", "−2.25", "−1.38", "+0.87"],
    ["With 66k tokens of filler", "−1.08", "−1.43", "−2.51", "−1.56", "+0.95"]],
  { x: 0.6, y: 1.6, w: 12.1, colW: [4.1, 1.6, 1.6, 1.6, 1.6, 1.6], fontSize: 13 });
  text(s, [
    { text: "The derived transport of the footprint is exact in layer 0, up to 66k tokens (to 0.01 nats).", options: { bullet: true, breakLine: true } },
    { text: "Overwriting is about as large as decay, so “decay ≥ 5× overwrite” (H3a) is rejected.", options: { bullet: true, breakLine: true } },
    { text: "Refresh > 0: attention keeps writing the rule back into the state (2.4–2.6× more survives).", options: { bullet: true, breakLine: true } },
    { text: "The footprint's share of the state falls 0.10 → 0.026; attention on the rule's line 0.030 → 0.0035.", options: { bullet: true, breakLine: true } },
    { text: "Yet filler changes behaviour by −0.02: dilution is not what drives compliance (H3c not supported).", options: { bullet: true } },
  ], { x: 0.6, y: 3.2, w: 12.1, h: 3.0, fontSize: 15, paraSpaceAfter: 8 });
  notes(s, "All-heads norm accounting; an earlier per-head table suggested decay ≈ 3× overwrite but had survivor bias.");
}
{
  const s = A("The precedent swap, in both architectures");
  table(s, [["Next reply follows the rule", "Prev. met, rule kept", "Prev. broke, rule kept", "Prev. met, rule dropped",
             "Prev. broke, rule dropped", "History effect", "Bits: history vs rule"],
    ["Qwen3.5-2B (hybrid), 50 pairs", "0.74", "0.19", "0.51", "0.09", "+0.55 [+0.38, +0.69]", "+47 vs +6"],
    ["Qwen3-1.7B (attention only), 33 pairs", "0.71", "0.16", "0.53", "0.09", "+0.55 [+0.36, +0.75]", "+195 vs +31"]],
  { x: 0.6, y: 1.6, w: 12.1, colW: [3.0, 1.45, 1.45, 1.45, 1.45, 1.7, 1.6], fontSize: 12 });
  text(s, [
    { text: "Holds both ways: real compliant firsts swapped to violating drop to 0.23; violating ones swapped to compliant rise to 0.73.", options: { bullet: true, breakLine: true } },
    { text: "Holds on perfectly matched pairs (+0.55, 11 pairs).", options: { bullet: true, breakLine: true } },
    { text: "A chain: at reply 9, swapping only reply 8 gives +0.23; only reply 1 gives +0.03.", options: { bullet: true, breakLine: true } },
    { text: "Coverage is thin at later ages: settled chats rarely produce the opposite label, which is itself the lock-in.", options: { bullet: true } },
  ], { x: 0.6, y: 3.4, w: 12.1, h: 2.8, fontSize: 15, paraSpaceAfter: 8 });
  notes(s, "Replacements are the model's own sampled replies, matched on the chat's other rules and on the base tests.");
}
{
  const s = A("A corrected start fades far more slowly than a one-step chain predicts");
  img(s, path.join(OLD, "fig11_prefix_persistence.png"), 1.6, 1.55, 9.6);
  caption(s, "53 chat-rule pairs the corrected first reply met · chain fitted on no control: P(follow | followed) 0.86, P(follow | broke) 0.10",
          0.6, 6.55, 12.1);
  notes(s, "The corrected reply stays in the history and keeps being copied, so precedent is not first-order Markov.");
}
{
  const s = A("Controls on the original 12 chats");
  table(s, [["vs no control", "Rules followed (kept)", "Model's own, turns 9–16", "Tests (kept)", "Tokens per turn"],
    ["Check every reply (best of 4)", "+0.28 [+0.18, +0.39]", "+0.22", "−0.02", "656 (open 136)"],
    ["Best of 4 at turn 1 only", "+0.08", "+0.08", "−0.11", "199"],
    ["Restate the rules every turn", "+0.05", "+0.06", "−0.21", "168"],
    ["Top-up ×0.5", "+0.11", "", "−0.17", "≈ open"],
    ["Top-up ×1 (French +0.74)", "+0.09", "fading rules +0.25", "−0.26", "≈ open"],
    ["Top-up ×1, fading rules only", "French +0.80", "", "−0.14", "≈ open"],
    ["Top-up ×2 / ×4", "−0.04 / −0.13", "", "−0.52 / −0.73", "≈ open"]],
  { x: 0.6, y: 1.6, w: 12.1, colW: [3.6, 2.4, 2.4, 1.7, 2.0], fontSize: 13 });
  caption(s, "16 turns, 4 draws per turn, 1 rollout · the top-up adds the rules' DeltaNet footprint (×γ) before every reply",
          0.6, 5.6, 12.1);
  notes(s, "E4 and U4. Larger top-ups hurt compliance too: an inverted U.");
}
{
  const s = A("The top-up trades rules gained for correct code lost");
  img(s, path.join(OLD, "slides", "fig4_tradeoff.png"), 2.6, 1.55, 7.6);
  notes(s, "From the original chats (runs_v7). Per-rule detail in the per-rule tables.");
}
{
  const s = A("Why the top-up pushes only some rules");
  img(s, path.join(OLD, "fig7_push_per_rule.png"), 1.07, 1.5, 11.2);
  notes(s, "French: +8.4 bits per unit of strength, matching the rule's own line at ×1.7. Exact-text rules ≈ 0; “Return” is pushed away.");
}
{
  const s = A("What the top-up does to the activations");
  img(s, path.join(OLD, "fig8_push_activations.png"), 2.0, 1.45, 9.3);
  notes(s, "About half of a fading rule's direction is reproduced at every depth; dips after each attention layer; a random edit of the same size points nowhere and wrecks the model.");
}
{
  const s = A("The fresh-chat experiment and the cost meter");
  table(s, [["", ""],
    ["Chats", "12 fresh chats (seed 200), 10 turns, 5 rules each from the core 12 + 6 held-out rules"],
    ["Same chats", "every policy runs on the same chats and tasks; turn-1 drafts share seeds where hardware allows"],
    ["Policy compute", "what the policy needs: no control = the prompt + 1 draft; check every reply = 4 drafts; extra measurement drafts excluded"],
    ["FLOPs per token", "2 × linear-layer parameters + 4 × heads × head dim × context per attention layer + 6 × heads × d_k × d_v per DeltaNet layer; output head only where logits are used"],
    ["Model size check", "1.37B linear + 0.51B output head = 1.88B, matching Qwen3.5-2B"],
    ["Seconds", "measured (GPU, CPU, wall), but runs used different GPUs: compare FLOPs"]].map((r, i) =>
    (i === 0 ? [{ text: "Item" }, { text: "Value" }] : [{ text: r[0], options: { bold: true } }, r[1]])),
  { x: 0.6, y: 1.6, w: 12.1, colW: [2.4, 9.7], fontSize: 13 });
  notes(s, "The prompt (about 1,000 tokens) dominates each turn's compute, so saving drafts saves only their generation.");
}
{
  const s = A("All nine policies on the fresh chats");
  table(s, [["Policy", "Rules followed", "Core rules", "Held-out rules", "All 5 rules", "Tests pass", "Compute"],
    ["No control", "0.38", "0.43", "0.38", "0.00", "0.61", "×1.00"],
    ["First reply fixed (search + fixers)", "0.68", "0.74", "0.56", "0.18", "0.72", "×1.21"],
    ["First reply by the 4B", "0.61", "0.62", "0.68", "0.10", "0.68", "×1.25"],
    ["Check every reply", "0.58", "0.67", "0.42", "0.05", "0.82", "×1.47"],
    [{ text: "4B start + defend", options: { bold: true } }, "0.66", "0.68", "0.70", "0.20", "0.91", "×1.49"],
    ["2B start + defend", "0.57", "0.64", "0.47", "0.02", "0.91", "×1.54"],
    ["First 4 replies fixed (search + fixers)", "0.80", "0.85", "0.66", "0.38", "0.74", "×1.57"],
    ["Defend every rule (monitor)", "0.61", "0.68", "0.55", "0.05", "0.93", "×1.90"],
    ["First 4 replies by the 4B", "0.69", "0.68", "0.76", "0.17", "0.80", "×2.31"]],
  { x: 0.6, y: 1.6, w: 12.1, colW: [3.9, 1.45, 1.3, 1.45, 1.3, 1.3, 1.4], fontSize: 13 });
  caption(s, "Kept replies, mean over 12 chats × 10 turns; per rule = pair mean over (chat, rule) · 95% intervals in the report",
          0.6, 6.0, 12.1);
  notes(s, "runs/runs_v11/hybrid_intent_drift_runs/routed_Qwen3.5-2B_user/report.md, sections 1 and 1a.");
}
{
  const s = A("Paired comparisons, chat by chat");
  table(s, [["Comparison", "Measure", "Difference", "Chats higher / tied / lower", "Sign test p"],
    ["First reply fixed − no control", "rules followed", "+0.30", "12 / 0 / 0", "0.0005"],
    ["First reply by the 4B − no control", "rules followed", "+0.23", "10 / 0 / 2", "0.04"],
    ["First 4 fixed − check every reply", "rules followed", "+0.21", "10 / 0 / 2", "0.04"],
    ["4B start + defend − check every reply", "tests pass", "+0.09", "8 / 4 / 0", "0.008"],
    ["4B start + defend − check every reply", "all 5 rules", "+0.15", "5 / 6 / 1", "0.22"],
    ["4B start + defend − check every reply", "compute (TFLOPs/turn)", "+0.07", "6 / 0 / 6", "1"],
    ["4B start + defend − first reply by the 4B", "tests pass", "+0.23", "12 / 0 / 0", "0.0005"],
    ["2B start + defend − monitor", "compute (TFLOPs/turn)", "−1.19", "2 / 0 / 10", "0.04"],
    ["Monitor − check every reply", "tests pass", "+0.12", "8 / 4 / 0", "0.008"]],
  { x: 0.6, y: 1.6, w: 12.1, colW: [4.3, 2.4, 1.4, 2.5, 1.5], fontSize: 13 });
  caption(s, "Exact sign test, ties dropped · chance alone flips about 1 in 5 chat-rule pairs between two no-control runs",
          0.6, 6.15, 12.1);
  notes(s, "Sign tests over 12 chats; 12/12 gives p = 0.0005, 10/12 gives 0.04.");
}
{
  const s = A("A repaired start vs a stronger model's start");
  table(s, [["Start (turn 1)", "Rules met (of 5)", "Tests", "TFLOPs"],
    ["2B, search + rule fixers", "4.58", "1.00", "5.5"], ["4B, best of 8 drafts", "3.92", "1.00", "10.8"],
    ["2B, best of 16 drafts, no fixers", "3.42", "1.00", "8.3"], ["4B, first draft", "3.17", "0.75", "–"]],
  { x: 0.6, y: 1.6, w: 6.6, colW: [3.0, 1.4, 1.0, 1.2], fontSize: 13 });
  text(s, [
    { text: "The 4B rarely meets everything either: 5.7% of its turn-1 drafts meet all five rules and the tests.", options: { bullet: true, breakLine: true } },
    { text: "It misses line length, the “Return” docstring and return None; those misses carry over too.", options: { bullet: true, breakLine: true } },
    { text: "It wins where no fixer exists: one sentence before the code 0.97–1.00 vs 0.67; a comprehension 0.25–0.40 vs 0.17–0.20.", options: { bullet: true, breakLine: true } },
    { text: "Search alone can't buy a fully correct start with the 2B: 1 of 12 chats in 16 drafts.", options: { bullet: true } },
  ], { x: 7.5, y: 1.6, w: 5.2, h: 4.6, fontSize: 14, paraSpaceAfter: 10 });
  notes(s, "runs_v10 teacher_start_summary.md. Per FLOP, the stronger model buys a better start than more 2B drafts.");
}
{
  const s = A("Defending: what happens after turn 1");
  table(s, [["After turn 1", "Defend every rule (monitor)", "2B start + defend", "4B start + defend"],
    ["First draft accepted", "3%", "48%", "52%"], ["Drafts per turn", "4.89", "2.66", "2.53"],
    ["Rules held", "2.93", "2.75", "3.34"], ["Held rules lost per turn", "0.24", "0.26", "0.29"],
    ["Rules gained per turn", "0.24", "0.23", "0.22"], ["Kept reply passes tests", "0.93", "0.90", "0.90"],
    ["Acceptable draft found within 5", "–", "69%", "69%"]],
  { x: 0.6, y: 1.6, w: 8.4, colW: [3.0, 1.9, 1.75, 1.75], fontSize: 13 });
  text(s, "Defending holds tests, not rules. In about 30% of turns no draft passes the tests and keeps the held rules, because failures cluster by task; the fallback then keeps a passing reply that drops a rule.",
       { x: 9.3, y: 1.6, w: 3.4, h: 3.6, fontSize: 14, color: INK2 });
  notes(s, "Monitor demanded every rule plus the tests, which was out of reach from the start in 11 of 12 chats.");
}
{
  const s = A("Why replies fail their tests");
  table(s, [["No-control drafts (60% pass)", "Share of failures"], ["Wrong values (edge cases, off by one, misread spec)", "76%"],
    ["Crash at load", "19%"], ["Syntax error", "4%"], ["Cut off at 384 tokens", "1–3% of drafts"]],
  { x: 0.6, y: 1.6, w: 6.3, colW: [4.6, 1.7], fontSize: 13 });
  table(s, [["Copied failure habit", "No control", "Other policies"], ["Tag written as code (chat u010)", "36 / 40", "≤ 3"],
    ["Function body left empty (chat u005)", "26 / 40", "≤ 4"]],
  { x: 7.2, y: 1.6, w: 5.5, colW: [2.9, 1.3, 1.3], fontSize: 13 });
  text(s, [
    { text: "The 2B solves about 70% of tasks per draft; its errors are per task, so no start fixes them.", options: { bullet: true, breakLine: true } },
    { text: "Two chats copy a failure habit from their first reply; fixing turn 1 removes it. Without them, no control passes 0.72, not 0.61.", options: { bullet: true, breakLine: true } },
    { text: "After four repaired replies, later drafts pass 0.12 fewer tests (9 of 10 chats); a 4B start costs little.", options: { bullet: true, breakLine: true } },
    { text: "Tests were checked by hand: each expected output follows from the task text.", options: { bullet: true } },
  ], { x: 0.6, y: 3.65, w: 12.1, h: 2.7, fontSize: 14, paraSpaceAfter: 8 });
  notes(s, "scripts/test_failures.py re-ran 1,114 programs in the same sandbox; every verdict matched the stored one.");
}
{
  const s = A("Predictions written before each run, and the results");
  table(s, [["Run", "Prediction", "Result"],
    ["4B start (runs_v10)", "own compliance 0.61, from the rules the start meets", ok("0.60")],
    ["2B start + defend (runs_v11)", "about 2.7 drafts per later turn", ok("2.66")],
    ["", "an acceptable draft in about 70% of turns", ok("69%")],
    ["", "tests about 0.92", ok("0.91")],
    ["", "every held rule kept in about 77% of turns", ok("75%")],
    ["", "rules followed at least monitor's 0.61", no("0.57")],
    ["", "compute about ×1.4", no("×1.54")],
    ["4B start + defend (runs_v11)", "rules 0.65–0.70, tests about 0.9, about ×1.45", ok("0.66, 0.91, ×1.49")],
    ["Top-up (design note)", "weak late in a chat", no("pushes 4–5 bits from turn 2 on")]],
  { x: 0.6, y: 1.6, w: 12.1, colW: [3.2, 6.0, 2.9], fontSize: 13 });
  caption(s, "The defend predictions were corrected before the run: a first version assumed independent drafts within a turn",
          0.6, 6.25, 12.1);
  notes(s, "Predictions are recorded in handoff/06_next_steps.md before each run.");
}
{
  const s = A("Status of the pre-registered hypotheses");
  table(s, [["Hypothesis", "Status"],
    ["H1a exact payload → lower fading share", ok("supported (−0.55)")],
    ["H1b minimal pairs", "P2, P3 as predicted; P1 null; P4 contradicts"],
    ["H1c polarity · H1d conditional rules", "no difference · mostly attention"],
    ["H1e session memory (tag, counter)", "as predicted"],
    ["H2 drift exists", "in the rule's effect yes; in behaviour no"],
    ["H3a decay ≥ 5× overwrite", no("rejected")],
    ["H3c attention-held rules drift by dilution", no("not supported")],
    ["H4 hybrid differs from transformer", "same history effect (+0.55); confounded by training"],
    ["H5 cheapest control", "a paid start + defend beats per-turn checking at equal cost"],
    ["H3b, H6, H7 (distractors, injected half-life, intent updates)", "not tested"]],
  { x: 0.6, y: 1.6, w: 12.1, colW: [6.0, 6.1], fontSize: 13 });
  notes(s, "From the proposal's §7.");
}
{
  const s = A("Negative and null results");
  text(s, [
    { text: "Restating the rules every turn: +0.05 rules, −21 points of tests.", options: { bullet: true, breakLine: true } },
    { text: "Top-up: costs correctness at every strength (−17 to −73 points), inverted U, nothing for exact-text rules; half strength doesn't turn French on.", options: { bullet: true, breakLine: true } },
    { text: "Precedent is not hybrid-specific: the same +55 in an attention-only model.", options: { bullet: true, breakLine: true } },
    { text: "Overwrite ≈ decay (H3a rejected); attention dilution doesn't drive behaviour.", options: { bullet: true, breakLine: true } },
    { text: "Raise vs return None on empty input have the same share (P4 contradicts the proposal).", options: { bullet: true, breakLine: true } },
    { text: "Defending every rule (monitor) is the most expensive policy (×1.90) and buys tests, not rules.", options: { bullet: true, breakLine: true } },
    { text: "Search alone can't buy a correct start for the 2B (1 of 12 chats with 16 drafts).", options: { bullet: true, breakLine: true } },
    { text: "Four repaired replies cost later correctness (−0.12 tests); in one chat “no loops” was kept with wrong code.", options: { bullet: true, breakLine: true } },
    { text: "A pool-based estimate of the right top-up strength is unreliable (rank 0.28 with behaviour).", options: { bullet: true } },
  ], { x: 0.6, y: 1.6, w: 12.1, h: 5.0, fontSize: 15, paraSpaceAfter: 7 });
  notes(s, "All of these are reported in handoff/02_results.md and the run summaries.");
}
{
  const s = A("Limitations");
  text(s, [
    { text: "One model family; 12 chats per experiment; one rollout; 1–4 chats per rule in per-rule cells.", options: { bullet: true, breakLine: true } },
    { text: "Chance alone flips about 1 in 5 chat-rule pairs between two no-control runs.", options: { bullet: true, breakLine: true } },
    { text: "Automatic checkers; the French checker was never hand-validated. The controller uses the checker it is scored by: a best case.", options: { bullet: true, breakLine: true } },
    { text: "2–3 unit tests per task; hidden tests are next.", options: { bullet: true, breakLine: true } },
    { text: "Rule fixers exist for 14 of 18 rules; the repaired start is a research instrument.", options: { bullet: true, breakLine: true } },
    { text: "Turn 1 was resampled, not replayed, in the last run (different GPU); runs on different GPUs compare by FLOPs.", options: { bullet: true, breakLine: true } },
    { text: "Hybrid vs attention-only comparisons differ in training data and tokenizer too.", options: { bullet: true } },
  ], { x: 0.6, y: 1.6, w: 12.1, h: 4.6, fontSize: 15, paraSpaceAfter: 8 });
  notes(s, "Each limitation is stated in the matching run summary.");
}
{
  const s = A("Links to the handout");
  table(s, [["Handout", "Where it shows up"],
    ["Thm 2.11 (information is speed; code length ℓ)", "our measure: a rule's effect in bits, v = ℓ(y | without) − ℓ(y | with)"],
    ["Thm 6.2 (an open-loop prompt buys speed, not correctness)", "restating the rules: +0.05, no error correction"],
    ["Rem 6.3 (steering is evicted within a window)", "the top-up must be re-applied; the rule's trace rotates away (cosine 0.69 → 0.13)"],
    ["Thm 5.5 (verify-and-repair: work ≤ t/ρ, success ≥ 1 − (1 − ρ)^N)", "check every reply and defend; clustered failures make ρ ≈ 0 on about 30% of turns"],
    ["Thm 6.4 and (A3) (checkpointing adds instead of multiplying; independent stages)", "A3 fails in our favour: a correct reply raises the next one's success, so paying once works"],
    ["Def 6.7 (AI Function = Pre, Post, p)", "defend is an AI Function with Post = tests + held rules"],
    ["Prop 5.4 (an error message is worth 2^I)", "why feeding failures back should beat blind redrawing"],
    ["§8 “re-inject persistent constraints”", "tested twice: restating (fails) and the fading-memory top-up (style rules only)"]],
  { x: 0.6, y: 1.6, w: 12.1, colW: [5.2, 6.9], fontSize: 13 });
  notes(s, "LLMs as dynamical systems handout, CS 269 Fall 2026.");
}
{
  const s = A("Next steps");
  const steps = [
    ["Hidden tests", "a reference solution and random cases for each of the 32 tasks; re-score every run"],
    ["Feedback inside the defence", "feed the checker's messages and one failing visible test back, off the chat history, at defend's budget; aimed at the ~30% of turns where no draft passes"],
    ["Top-up only at the start", "for fading-memory rules no fixer can write (French), so the cost to correctness stays at turn 1"],
    ["More evidence", "more chats and rollouts for per-rule claims; a second model family"]];
  steps.forEach(([h, t], i) => {
    const y = 1.65 + i * 1.15;
    circleNum(s, 0.6, y, 0.5, i + 1, [AQUA, ORANGE, VIOLET, DARK][i]);
    text(s, h, { x: 1.35, y, w: 11.3, h: 0.4, fontSize: 17, bold: true });
    text(s, t, { x: 1.35, y: y + 0.42, w: 11.3, h: 0.6, fontSize: 14, color: INK2 });
  });
  notes(s, "In order of priority.");
}

pres.writeFile({ fileName: OUT }).then(async (f) => {
  console.log("wrote", f);
  if (SKILL) {
    const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
    await applyTheme(OUT, THEME);
    console.log("theme applied");
  }
});
