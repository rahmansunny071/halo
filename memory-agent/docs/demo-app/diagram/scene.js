// Skeleton elements for the demo layout. Coordinates in px; the app frame is 1200x780.
const C = {
  ink: "#1e1e1e", muted: "#868e96", line: "#ced4da", paper: "#ffffff", panel: "#f8f9fa",
  blue: ["#1971c2", "#d0ebff"], green: ["#2f9e44", "#d3f9d8"], orange: ["#e8590c", "#fff4e6"],
  red: ["#e03131", "#ffe3e3"], violet: ["#6741d9", "#e5dbff"], indigo: ["#4263eb", "#4263eb"],
};
const els = [];
const rect = (x, y, w, h, o = {}) => {
  const e = {
    type: "rectangle", x, y, width: w, height: h,
    strokeColor: o.stroke ?? C.line, backgroundColor: o.bg ?? "transparent",
    fillStyle: "solid", strokeWidth: o.sw ?? 1, roughness: o.rough ?? 1,
    strokeStyle: o.dashed ? "dashed" : "solid", roundness: o.square ? null : { type: 3 },
  };
  if (o.id) e.id = o.id;
  if (o.label) e.label = { text: o.label, fontSize: o.fs ?? 16, strokeColor: o.color ?? C.ink, fontFamily: o.ff ?? 5 };
  els.push(e);
  return e;
};
const text = (x, y, t, o = {}) =>
  els.push({ type: "text", x, y, text: t, fontSize: o.fs ?? 16, strokeColor: o.color ?? C.ink, fontFamily: o.ff ?? 5 });
const line = (x, y, w, h, o = {}) =>
  els.push({ type: "line", x, y, points: [[0, 0], [w, h]], strokeColor: o.stroke ?? C.line, strokeWidth: o.sw ?? 1, roughness: o.rough ?? 1 });
const chip = (x, y, w, [stroke, bg], label, o = {}) =>
  rect(x, y, w, 30, { stroke, bg, label, color: stroke, fs: o.fs ?? 14, ff: o.ff ?? 5 });

// --- Window and header ------------------------------------------------------------------------
rect(0, 0, 1200, 780, { stroke: C.ink, sw: 2, bg: C.paper, square: true });
line(0, 60, 1200, 0, { stroke: C.ink });
rect(18, 14, 32, 32, { stroke: C.violet[0], bg: C.violet[0] });
text(60, 10, "Memory Agent", { fs: 20 });
text(60, 36, "memory stays on this device", { fs: 13, color: C.muted });
rect(290, 16, 120, 28, { stroke: C.muted, dashed: true, label: "Mock model", fs: 14, color: C.muted });
rect(760, 14, 200, 32, { label: "Session 2 · Fri, Dec 4", fs: 14 });
rect(972, 14, 140, 32, { stroke: C.ink, label: "+ New session", fs: 14, id: "newsession" });
rect(1124, 14, 32, 32, { label: "⚙", fs: 16 });
rect(1164, 14, 24, 32, { label: "☾", fs: 14, stroke: "transparent" });

// --- Chat pane --------------------------------------------------------------------------------
line(760, 60, 0, 720, { stroke: C.ink });
text(250, 76, "─── SESSION 2 · FRI, DEC 4 ───", { fs: 13, color: C.muted });

rect(440, 106, 300, 40, { stroke: C.indigo[0], bg: C.indigo[1], label: "I just moved to Lisbon from Berlin.", color: "#ffffff", fs: 15 });

rect(30, 160, 560, 82, { id: "trace", stroke: C.line, bg: C.panel });
text(44, 168, "MEMORY TRACE", { fs: 12, color: C.muted });
chip(44, 196, 230, C.blue, "search “home city” → 1 hit");
chip(284, 196, 290, C.orange, "update home_city: Berlin → Lisbon");
rect(30, 252, 560, 44, { stroke: C.line, label: "Updated: you live in Lisbon now. I kept Berlin as history.", fs: 15 });
text(40, 306, "Applied", { fs: 13, color: C.muted });
rect(100, 302, 100, 26, { label: "home_city", fs: 12, ff: 3 });
text(214, 306, "Explain", { fs: 14 });

rect(400, 350, 340, 40, { stroke: C.indigo[0], bg: C.indigo[1], label: "Recommend a restaurant for tonight?", color: "#ffffff", fs: 15 });
rect(30, 404, 560, 62, { stroke: C.line, bg: C.panel });
text(44, 410, "MEMORY TRACE", { fs: 12, color: C.muted });
chip(44, 430, 330, C.blue, "search “likes favorite cuisine” → 1 hit");
rect(30, 476, 600, 84, { id: "answer", stroke: C.line });
text(46, 486, "I'd go with Lotus Garden, since you like spicy Thai food.\nI skipped Brasa Grill (meat: you're vegetarian) and\nSatay House (peanuts: you're allergic).", { fs: 15 });
text(40, 572, "Decided by", { fs: 13, color: C.ink });
rect(126, 567, 150, 26, { stroke: C.violet[0], bg: C.violet[1], label: "profile · Allergies", fs: 12, ff: 3, color: C.violet[0] });
rect(286, 567, 180, 26, { stroke: C.violet[0], bg: C.violet[1], label: "likes_spicy_thai_food", fs: 12, ff: 3, color: C.violet[0] });
rect(478, 565, 90, 30, { id: "explain", stroke: C.ink, label: "Explain", fs: 14 });

line(0, 640, 760, 0);
text(616, 658, "DEMO 8/10", { fs: 12, color: C.muted });
chip(20, 650, 190, C.red, "Forget something  >");
rect(220, 650, 150, 30, { label: "Check it's gone", fs: 14, color: C.muted });
rect(380, 650, 130, 30, { label: "Cook instead", fs: 14, color: C.muted });
rect(20, 696, 720, 64, { stroke: C.ink });
text(36, 718, "Tell me something, ask about the past, or ask for a recommendation…", { fs: 15, color: C.muted });
rect(690, 710, 38, 36, { stroke: C.indigo[0], bg: C.indigo[1], label: "↑", color: "#ffffff", fs: 18 });

// --- Memory pane ------------------------------------------------------------------------------
rect(760, 60, 440, 720, { stroke: "transparent", bg: C.panel, square: true });
text(780, 74, "Memory", { fs: 18 });
text(780, 98, "2 notes · 3 versions · 1 forgotten · profile ~10 tok", { fs: 12, color: C.muted });
rect(780, 122, 400, 36, { stroke: C.line, bg: "#e9ecef" });
rect(784, 126, 128, 28, { stroke: C.line, bg: C.paper, label: "Notes", fs: 14 });
text(950, 131, "Profile", { fs: 14, color: C.muted });
text(1080, 131, "Activity", { fs: 14, color: C.muted });

rect(780, 172, 400, 76, { id: "profile", stroke: C.violet[0], bg: "#f3f0ff" });
text(794, 180, "PINNED PROFILE", { fs: 13, color: C.violet[0] });
text(1036, 181, "in every conversation", { fs: 12, color: C.muted });
rect(794, 206, 150, 28, { stroke: C.violet[0], bg: C.paper, label: "Diet: vegetarian", fs: 13 });
rect(954, 206, 160, 28, { stroke: C.violet[0], bg: C.paper, label: "Allergies: peanuts", fs: 13 });

rect(780, 262, 400, 34, { stroke: C.line, bg: C.paper });
text(796, 270, "memory_search, as the model would", { fs: 13, color: C.muted });

rect(780, 310, 400, 150, { id: "homecard", stroke: C.line, bg: C.paper });
text(794, 320, "home_city", { fs: 15, ff: 3 });
rect(1086, 318, 82, 24, { stroke: C.line, bg: "#f1f3f5", label: "v2 · current", fs: 11 });
text(794, 348, "Lisbon (moved from Berlin)", { fs: 17 });
text(794, 374, "saved Dec 4 · session 2: “I just moved to Lisbon…”", { fs: 12, color: C.muted });
line(796, 398, 0, 50, { stroke: C.orange[0], sw: 2 });
text(806, 398, "SUPERSEDED HISTORY", { fs: 11, color: C.orange[0] });
text(806, 416, "Berlin", { fs: 15, color: C.muted });
line(804, 428, 54, 0, { stroke: C.orange[0], sw: 2, rough: 0 });
text(806, 436, "v1 · saved Dec 3 · superseded Dec 4", { fs: 11, color: C.muted });

rect(780, 474, 400, 106, { id: "forgetcard", stroke: C.red[0], dashed: true, bg: "#fff5f5" });
text(794, 484, "sister_name", { fs: 15, ff: 3 });
rect(1080, 482, 88, 24, { stroke: C.red[0], bg: C.paper, label: "✕ forgotten", fs: 11, color: C.red[0] });
text(794, 512, "Value erased on request (Dec 4). Only this marker remains.", { fs: 12, color: C.muted });
rect(794, 538, 372, 30, { stroke: C.green[0], bg: C.green[1], label: "Leak check: 0 occurrences anywhere in the app", fs: 12, color: C.green[0] });

rect(780, 594, 400, 80, { stroke: C.line, bg: C.paper });
text(794, 604, "likes_spicy_thai_food", { fs: 15, ff: 3 });
rect(1086, 602, 82, 24, { stroke: C.line, bg: "#f1f3f5", label: "v1 · current", fs: 11 });
text(794, 632, "Likes: spicy Thai food.", { fs: 16 });
text(794, 654, "saved Dec 3 · session 1", { fs: 12, color: C.muted });

line(760, 740, 440, 0);
text(778, 752, "Stored in this browser · 23 KB      Export · Import · Reset", { fs: 12, color: C.muted, id: "footer" });

// --- Callouts ---------------------------------------------------------------------------------
const note = (x, y, w, h, n, title, body, [stroke, bg], to) => {
  rect(x, y, w, h, { stroke, bg, sw: 2 });
  text(x + 12, y + 10, `${n}  ${title}`, { fs: 17, color: stroke });
  text(x + 12, y + 36, body, { fs: 14, color: C.ink });
  const [sx, sy] = to.from;
  els.push({
    type: "arrow", x: sx, y: sy, points: [[0, 0], [to.x - sx, to.y - sy]],
    strokeColor: stroke, strokeWidth: 2, roughness: 1, endArrowhead: "arrow",
  });
};
// Left side: the chat.
note(-420, 120, 360, 92, "1", "Create / update, visibly", "Each memory tool call is a chip under\nthe reply, colored by operation.", C.orange, { from: [-60, 166], x: 26, y: 200 });
note(-420, 250, 360, 92, "2", "Apply", "Profile and preferences shape answers\nwithout being asked about.", C.violet, { from: [-60, 300], x: 26, y: 516 });
note(-420, 500, 360, 112, "3", "Explain", "What it read and wrote, where each\nmemory came from, and which ones change\nthe answer when removed (ablation).", C.blue, { from: [-60, 600], x: 520, y: 600 });
note(-420, 650, 360, 92, "4", "Guided demo", "A 10-step script through the whole\nlifecycle; each chip fills the composer.", C.green, { from: [-60, 690], x: 16, y: 666 });
// Right side: memory.
note(1260, 20, 380, 92, "5", "New session", "Clears the chat. The model never sees it\nagain; only memory carries over.", C.green, { from: [1260, 66], x: 1114, y: 40 });
note(1260, 150, 380, 92, "6", "Pinned profile", "Pasted into every system prompt.\n~300-token budget, 600 hard cap.", C.violet, { from: [1260, 196], x: 1184, y: 208 });
note(1260, 300, 380, 112, "7", "Update keeps history", "The old value stays, struck through and\ndated, so “where did I live before?”\nstill works.", C.orange, { from: [1260, 356], x: 1184, y: 420 });
note(1260, 460, 380, 112, "8", "Forget is real", "Every version erased; only a tombstone.\nThe leak check scans the store, chat,\nsnapshots and traces.", C.red, { from: [1260, 516], x: 1184, y: 528 });
note(1260, 620, 380, 92, "9", "Stays local", "All memory lives in localStorage.\nExport/import = Python MemoryStore JSON.", C.blue, { from: [1260, 666], x: 1184, y: 756 });

text(-420, -60, "Memory Agent demo · layout", { fs: 28 });
text(-420, -22, "Chat on the left, live memory on the right. Numbers mark what each part shows.", { fs: 16, color: C.muted });

// Redraw the window border on top of the panels.
rect(0, 0, 1200, 780, { stroke: C.ink, sw: 2, square: true });

export default els;
