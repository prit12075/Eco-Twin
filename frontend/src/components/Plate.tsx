"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ImagePlus,
  X,
  RotateCcw,
  AlertTriangle,
  Trash2,
  Plus,
  Info,
  ChevronDown,
  Check,
} from "lucide-react";

/* ------------------------------------------------------------------ *
 *  Plate — an editorial kitchen notebook for calorie estimates.
 *  Left: photograph -> estimate.  Right: body stats -> daily target.
 * ------------------------------------------------------------------ */

/* ---------- palette (exact hex lives in inline styles, per spec) ---- */
const C = {
  paper: "#FAF7F2",
  paperDeep: "#F2EDE4",
  ink: "#1A1714",
  inkSoft: "#463F37",
  muted: "#6B6156",
  rule: "#E0D8CB",
  ruleSoft: "#EBE5DA",
  accent: "#B4541E",
  accentWash: "#F6E9E0",
};

const SERIF = 'ui-serif, Georgia, "Iowan Old Style", "Times New Roman", serif';
const SANS =
  'ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';

/* ---------- types --------------------------------------------------- */
type Confidence = "high" | "medium" | "low";

interface FoodItem {
  name: string;
  grams: number;
  calories: number;
  protein_g: number;
  carbs_g: number;
  fat_g: number;
}

interface Totals {
  calories: number;
  protein_g: number;
  carbs_g: number;
  fat_g: number;
}

interface Estimate {
  dish: string;
  confidence: Confidence;
  estimated_grams: number;
  items: FoodItem[];
  total: Totals;
  assumptions: string;
}

interface Prepared {
  dataUrl: string;
  base64: string;
  mime: string;
  bytes: number;
  name: string;
}

interface LoggedMeal {
  id: number;
  dish: string;
  at: string;
  calories: number;
  protein_g: number;
  carbs_g: number;
  fat_g: number;
  grams: number;
  confidence: Confidence;
}

type Phase = "empty" | "ready" | "loading" | "done" | "error";

/* ---------- small numeric helpers ----------------------------------- */
const toNum = (v: unknown): number => {
  const n = typeof v === "number" ? v : parseFloat(String(v ?? "").replace(/[^0-9.\-]/g, ""));
  return Number.isFinite(n) ? n : 0;
};
const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n));
const fmt = (n: number) => (Number.isFinite(n) ? Math.round(n).toLocaleString() : "—");
const fmt1 = (n: number) => (Number.isFinite(n) ? (Math.round(n * 10) / 10).toString() : "—");

const BAND: Record<Confidence, number> = { high: 0.12, medium: 0.22, low: 0.35 };

/* ---------- tweened number (smooth readouts) ------------------------ */
function useTween(target: number, ms = 300): number {
  const [display, setDisplay] = useState(target);
  const ref = useRef(target);
  useEffect(() => {
    ref.current = display;
  });
  useEffect(() => {
    if (!Number.isFinite(target)) {
      setDisplay(target);
      return;
    }
    const reduce =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const from = ref.current;
    if (reduce || from === target || !Number.isFinite(from)) {
      setDisplay(target);
      return;
    }
    let raf = 0;
    const t0 = performance.now();
    const step = (t: number) => {
      const p = Math.min(1, (t - t0) / ms);
      const e = 1 - Math.pow(1 - p, 3);
      setDisplay(from + (target - from) * e);
      if (p < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [target, ms]);
  return display;
}

function Num({ value, decimals = 0 }: { value: number; decimals?: number }) {
  const v = useTween(value);
  return <>{decimals ? fmt1(v) : fmt(v)}</>;
}

/* ---------- image prep --------------------------------------------- */
const ALLOWED = ["image/jpeg", "image/png", "image/gif", "image/webp"];
const MAX_BYTES = 3_600_000;

const bytesOfDataUrl = (d: string) => {
  const i = d.indexOf(",");
  return i < 0 ? 0 : Math.floor((d.length - i - 1) * 0.75);
};

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("This file could not be decoded as an image."));
    img.src = src;
  });
}

async function prepareImage(file: File): Promise<Prepared> {
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const fr = new FileReader();
    fr.onerror = () => reject(new Error("This file could not be read."));
    fr.onload = () => resolve(String(fr.result || ""));
    fr.readAsDataURL(file);
  });

  const mime = (file.type || "").toLowerCase();
  const bytes = bytesOfDataUrl(dataUrl);
  if (ALLOWED.includes(mime) && bytes <= MAX_BYTES) {
    return { dataUrl, base64: dataUrl.slice(dataUrl.indexOf(",") + 1), mime, bytes, name: file.name };
  }

  // Unsupported type or too heavy — re-encode to JPEG at a sane size.
  const img = await loadImage(dataUrl);
  const maxDim = 1400;
  const scale = Math.min(1, maxDim / Math.max(img.width || 1, img.height || 1));
  const w = Math.max(1, Math.round((img.width || 1) * scale));
  const h = Math.max(1, Math.round((img.height || 1) * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("This browser could not process the image.");
  ctx.fillStyle = "#FFFFFF";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0, w, h);

  let q = 0.82;
  let out = canvas.toDataURL("image/jpeg", q);
  while (bytesOfDataUrl(out) > MAX_BYTES && q > 0.4) {
    q -= 0.15;
    out = canvas.toDataURL("image/jpeg", q);
  }
  if (bytesOfDataUrl(out) > MAX_BYTES) throw new Error("That image is too large to send.");
  return {
    dataUrl: out,
    base64: out.slice(out.indexOf(",") + 1),
    mime: "image/jpeg",
    bytes: bytesOfDataUrl(out),
    name: file.name,
  };
}

/* ---------- model plumbing ------------------------------------------ */
const PROMPT = `You are a nutrition estimator looking at a photograph of a meal.

Reply with ONLY raw JSON. No preamble, no commentary, no markdown code fences.

Use exactly this shape:
{
  "dish": string,
  "confidence": "high" | "medium" | "low",
  "estimated_grams": number,
  "items": [{ "name": string, "grams": number, "calories": number, "protein_g": number, "carbs_g": number, "fat_g": number }],
  "total": { "calories": number, "protein_g": number, "carbs_g": number, "fat_g": number },
  "assumptions": string
}

Rules:
- Break the meal into its visible components, at most 8 items.
- "grams" is the cooked, edible weight of that component as served.
- Each item's macros must match that item at that gram weight.
- "total" must be the sum of the items; "estimated_grams" the sum of item grams.
- "confidence" is "high" only when both the dish and the portion size are unambiguous.
- "assumptions" is one short sentence naming the cooking method and portion reference you assumed, e.g. "assumed oil-cooked, medium 22cm plate".
- If the image contains no food at all, return dish "No food detected", confidence "low", estimated_grams 0, items [], every total 0, and say what you see instead in "assumptions".
- All numbers must be plain JSON numbers: no units, no quotes, no ranges.`;

function extractJson(raw: string): string {
  let t = (raw || "").trim();
  t = t.replace(/^```[a-zA-Z]*\s*/, "").replace(/```\s*$/, "").trim();
  const s = t.indexOf("{");
  const e = t.lastIndexOf("}");
  if (s !== -1 && e > s) t = t.slice(s, e + 1);
  return t;
}

function normalize(parsed: unknown): Estimate {
  if (!parsed || typeof parsed !== "object") throw new Error("shape");
  const p = parsed as Record<string, unknown>;

  const rawItems = Array.isArray(p.items) ? p.items : [];
  const items: FoodItem[] = rawItems
    .filter((x): x is Record<string, unknown> => !!x && typeof x === "object")
    .slice(0, 12)
    .map((x) => ({
      name: String(x.name ?? "Unnamed item").slice(0, 80),
      grams: Math.max(0, toNum(x.grams)),
      calories: Math.max(0, toNum(x.calories)),
      protein_g: Math.max(0, toNum(x.protein_g)),
      carbs_g: Math.max(0, toNum(x.carbs_g)),
      fat_g: Math.max(0, toNum(x.fat_g)),
    }));

  const t = (p.total && typeof p.total === "object" ? p.total : {}) as Record<string, unknown>;
  const summed: Totals = items.reduce<Totals>(
    (a, i) => ({
      calories: a.calories + i.calories,
      protein_g: a.protein_g + i.protein_g,
      carbs_g: a.carbs_g + i.carbs_g,
      fat_g: a.fat_g + i.fat_g,
    }),
    { calories: 0, protein_g: 0, carbs_g: 0, fat_g: 0 }
  );

  const total: Totals = items.length
    ? summed
    : {
        calories: Math.max(0, toNum(t.calories)),
        protein_g: Math.max(0, toNum(t.protein_g)),
        carbs_g: Math.max(0, toNum(t.carbs_g)),
        fat_g: Math.max(0, toNum(t.fat_g)),
      };

  const conf = String(p.confidence ?? "").toLowerCase();
  const confidence: Confidence =
    conf === "high" || conf === "medium" || conf === "low" ? (conf as Confidence) : "low";

  const dish = String(p.dish ?? "").trim();
  const estimated_grams = items.length
    ? items.reduce((a, i) => a + i.grams, 0)
    : Math.max(0, toNum(p.estimated_grams));

  if (!dish && items.length === 0 && total.calories === 0) throw new Error("empty");

  return {
    dish: dish || "Unnamed dish",
    confidence,
    estimated_grams,
    items,
    total,
    assumptions: String(p.assumptions ?? "").trim(),
  };
}

/* ---------- unit conversion ----------------------------------------- */
const LB_PER_KG = 2.2046226218;
const kgToLb = (kg: number) => kg * LB_PER_KG;
const lbToKg = (lb: number) => lb / LB_PER_KG;
const cmToFtIn = (cm: number) => {
  const totalIn = cm / 2.54;
  let ft = Math.floor(totalIn / 12);
  let inch = Math.round(totalIn - ft * 12);
  if (inch === 12) {
    ft += 1;
    inch = 0;
  }
  return { ft, inch };
};
const ftInToCm = (ft: number, inch: number) => (ft * 12 + inch) * 2.54;

const ACTIVITY: { key: string; label: string; note: string; mult: number }[] = [
  { key: "sedentary", label: "Sedentary", note: "desk job, little exercise", mult: 1.2 },
  { key: "light", label: "Lightly active", note: "1–3 sessions a week", mult: 1.375 },
  { key: "moderate", label: "Moderately active", note: "3–5 sessions a week", mult: 1.55 },
  { key: "active", label: "Active", note: "6–7 sessions a week", mult: 1.725 },
  { key: "very", label: "Very active", note: "physical job or twice daily", mult: 1.9 },
];

const GOALS: { key: string; label: string; adj: number }[] = [
  { key: "cut", label: "Cut", adj: -0.15 },
  { key: "maintain", label: "Maintain", adj: 0 },
  { key: "bulk", label: "Lean bulk", adj: 0.1 },
];

/* ---------- presentational atoms ------------------------------------ */
function Eyebrow({ numeral, children }: { numeral: string; children: React.ReactNode }) {
  return (
    <div className="flex items-baseline gap-3">
      <span
        className="text-xs uppercase tracking-widest tabular-nums"
        style={{ color: C.accent, fontFamily: SANS, letterSpacing: "0.18em" }}
      >
        {numeral}
      </span>
      <h2
        className="text-xs uppercase tracking-widest"
        style={{ color: C.muted, fontFamily: SANS, letterSpacing: "0.18em" }}
      >
        {children}
      </h2>
    </div>
  );
}

function FieldLabel({ children, htmlFor }: { children: React.ReactNode; htmlFor?: string }) {
  return (
    <label
      htmlFor={htmlFor}
      className="mb-2 block text-xs uppercase tracking-wider"
      style={{ color: C.muted, letterSpacing: "0.12em" }}
    >
      {children}
    </label>
  );
}

function Segmented<T extends string>({
  value,
  onChange,
  options,
  label,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { key: T; label: string }[];
  label: string;
}) {
  return (
    <div
      role="group"
      aria-label={label}
      className="flex w-full overflow-hidden border"
      style={{ borderColor: C.rule }}
    >
      {options.map((o, i) => {
        const active = o.key === value;
        return (
          <button
            key={o.key}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(o.key)}
            className="plate-focus flex-1 px-3 py-2 text-sm transition-colors duration-200"
            style={{
              backgroundColor: active ? C.ink : "transparent",
              color: active ? C.paper : C.inkSoft,
              borderLeft: i === 0 ? "none" : `1px solid ${C.rule}`,
            }}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

function TextInput({
  id,
  value,
  onChange,
  suffix,
  ariaLabel,
  inputMode = "decimal",
}: {
  id?: string;
  value: string;
  onChange: (v: string) => void;
  suffix?: string;
  ariaLabel?: string;
  inputMode?: "decimal" | "numeric";
}) {
  return (
    <div className="relative">
      <input
        id={id}
        aria-label={ariaLabel}
        inputMode={inputMode}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="plate-focus w-full border bg-transparent px-3 py-2 text-sm tabular-nums"
        style={{ borderColor: C.rule, color: C.ink, paddingRight: suffix ? "2.75rem" : undefined }}
      />
      {suffix ? (
        <span
          className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-xs"
          style={{ color: C.muted }}
        >
          {suffix}
        </span>
      ) : null}
    </div>
  );
}

function Skeleton() {
  const rows = [0, 1, 2, 3];
  return (
    <div className="animate-pulse">
      <div className="mb-6 h-7 w-1/2" style={{ backgroundColor: C.paperDeep }} />
      <div className="mb-8 h-3 w-2/3" style={{ backgroundColor: C.ruleSoft }} />
      <div className="border-t" style={{ borderColor: C.rule }}>
        {rows.map((r) => (
          <div
            key={r}
            className="flex items-center justify-between gap-4 border-b py-4"
            style={{ borderColor: C.ruleSoft }}
          >
            <div className="h-3 flex-1" style={{ backgroundColor: C.ruleSoft, maxWidth: `${70 - r * 9}%` }} />
            <div className="h-3 w-12" style={{ backgroundColor: C.ruleSoft }} />
            <div className="h-3 w-16" style={{ backgroundColor: C.paperDeep }} />
          </div>
        ))}
      </div>
      <p className="mt-6 text-xs" style={{ color: C.muted }}>
        Reading the photograph…
      </p>
    </div>
  );
}

/* ================================================================== *
 *  Component
 * ================================================================== */
export default function Plate() {
  /* ---- photo half ---- */
  const [image, setImage] = useState<Prepared | null>(null);
  const [phase, setPhase] = useState<Phase>("empty");
  const [error, setError] = useState<string>("");
  const [result, setResult] = useState<Estimate | null>(null);
  const [portion, setPortion] = useState(1);
  const [gramEdits, setGramEdits] = useState<Record<number, string>>({});
  const [dragging, setDragging] = useState(false);
  const [justLogged, setJustLogged] = useState(false);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  /* ---- day log ---- */
  const [log, setLog] = useState<LoggedMeal[]>([]);
  const nextId = useRef(1);

  /* ---- calculator half ---- */
  const [units, setUnits] = useState<"metric" | "imperial">("metric");
  const [sex, setSex] = useState<"male" | "female">("female");
  const [ageStr, setAgeStr] = useState("32");
  const [kgStr, setKgStr] = useState("68");
  const [cmStr, setCmStr] = useState("170");
  const [lbStr, setLbStr] = useState("150");
  const [ftStr, setFtStr] = useState("5");
  const [inStr, setInStr] = useState("7");
  const [activity, setActivity] = useState("moderate");
  const [goal, setGoal] = useState("maintain");

  /* ---------------- image intake ---------------- */
  const acceptFile = useCallback(async (file: File | null | undefined) => {
    if (!file) return;
    if (!file.type.startsWith("image/") && !/\.(jpe?g|png|gif|webp|heic|heif)$/i.test(file.name)) {
      setPhase("error");
      setError("That does not look like an image file. Try a JPEG, PNG or WebP photo.");
      return;
    }
    try {
      const prepared = await prepareImage(file);
      setImage(prepared);
      setResult(null);
      setGramEdits({});
      setPortion(1);
      setError("");
      setPhase("ready");
    } catch (e) {
      setImage(null);
      setPhase("error");
      setError(e instanceof Error ? e.message : "That image could not be read.");
    }
  }, []);

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i++) {
        if (items[i].type.startsWith("image/")) {
          const f = items[i].getAsFile();
          if (f) {
            e.preventDefault();
            void acceptFile(f);
          }
          return;
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [acceptFile]);

  useEffect(() => () => abortRef.current?.abort(), []);

  /* ---------------- the estimate call ---------------- */
  const runEstimate = useCallback(async (img: Prepared | null) => {
    if (!img) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setPhase("loading");
    setError("");
    setResult(null);
    setGramEdits({});
    setPortion(1);

    try {
      const res = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          model: "claude-sonnet-4-6",
          max_tokens: 1000,
          messages: [
            {
              role: "user",
              content: [
                {
                  type: "image",
                  source: { type: "base64", media_type: img.mime, data: img.base64 },
                },
                { type: "text", text: PROMPT },
              ],
            },
          ],
        }),
      });

      const data: unknown = await res.json().catch(() => null);
      if (!res.ok) {
        const d = data as { error?: { message?: string } } | null;
        throw new Error(d?.error?.message || `The request failed (HTTP ${res.status}).`);
      }

      const blocks = (data as { content?: { type?: string; text?: string }[] } | null)?.content;
      const text = Array.isArray(blocks)
        ? blocks.filter((b) => b?.type === "text").map((b) => b.text || "").join("")
        : "";
      if (!text.trim()) throw new Error("The model returned an empty response.");

      let estimate: Estimate;
      try {
        estimate = normalize(JSON.parse(extractJson(text)));
      } catch {
        throw new Error("The model's reply was not valid JSON, so the numbers could not be read.");
      }

      setResult(estimate);
      setPhase("done");
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") return;
      setPhase("error");
      setError(e instanceof Error ? e.message : "Something went wrong while estimating.");
    }
  }, []);

  const clearPhoto = () => {
    abortRef.current?.abort();
    setImage(null);
    setResult(null);
    setGramEdits({});
    setPortion(1);
    setError("");
    setPhase("empty");
    if (fileRef.current) fileRef.current.value = "";
  };

  /* ---------------- scaling maths ---------------- */
  const baseGramsAt = (i: number, item: FoodItem) => {
    const raw = gramEdits[i];
    if (raw === undefined) return item.grams;
    if (raw.trim() === "") return 0;
    const n = parseFloat(raw);
    return Number.isFinite(n) && n >= 0 ? n : 0;
  };

  const scaled = useMemo(() => {
    if (!result) return null;
    const rows = result.items.map((item, i) => {
      const base = baseGramsAt(i, item);
      // ratio against the model's own per-gram density, then the master portion.
      const ratio = item.grams > 0 ? base / item.grams : 1;
      const f = ratio * portion;
      return {
        name: item.name,
        baseGrams: base,
        grams: base * portion,
        calories: item.calories * f,
        protein_g: item.protein_g * f,
        carbs_g: item.carbs_g * f,
        fat_g: item.fat_g * f,
      };
    });
    const total = rows.reduce(
      (a, r) => ({
        calories: a.calories + r.calories,
        protein_g: a.protein_g + r.protein_g,
        carbs_g: a.carbs_g + r.carbs_g,
        fat_g: a.fat_g + r.fat_g,
        grams: a.grams + r.grams,
      }),
      { calories: 0, protein_g: 0, carbs_g: 0, fat_g: 0, grams: 0 }
    );
    if (rows.length === 0) {
      return {
        rows,
        total: {
          calories: result.total.calories * portion,
          protein_g: result.total.protein_g * portion,
          carbs_g: result.total.carbs_g * portion,
          fat_g: result.total.fat_g * portion,
          grams: result.estimated_grams * portion,
        },
      };
    }
    return { rows, total };
  }, [result, gramEdits, portion]);

  const band = result ? BAND[result.confidence] : 0.25;
  const noFood = !!result && result.items.length === 0 && result.total.calories === 0;

  const logMeal = () => {
    if (!result || !scaled || noFood) return;
    setLog((prev) => [
      ...prev,
      {
        id: nextId.current++,
        dish: result.dish,
        at: new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }),
        calories: scaled.total.calories,
        protein_g: scaled.total.protein_g,
        carbs_g: scaled.total.carbs_g,
        fat_g: scaled.total.fat_g,
        grams: scaled.total.grams,
        confidence: result.confidence,
      },
    ]);
    setJustLogged(true);
    window.setTimeout(() => setJustLogged(false), 1600);
  };

  /* ---------------- calculator maths ---------------- */
  const switchUnits = (next: "metric" | "imperial") => {
    if (next === units) return;
    if (next === "imperial") {
      const kg = parseFloat(kgStr);
      const cm = parseFloat(cmStr);
      if (Number.isFinite(kg)) setLbStr((Math.round(kgToLb(kg) * 10) / 10).toString());
      if (Number.isFinite(cm)) {
        const { ft, inch } = cmToFtIn(cm);
        setFtStr(String(ft));
        setInStr(String(inch));
      }
    } else {
      const lb = parseFloat(lbStr);
      const ft = parseFloat(ftStr);
      const inch = parseFloat(inStr);
      if (Number.isFinite(lb)) setKgStr((Math.round(lbToKg(lb) * 10) / 10).toString());
      if (Number.isFinite(ft) || Number.isFinite(inch)) {
        const cm = ftInToCm(Number.isFinite(ft) ? ft : 0, Number.isFinite(inch) ? inch : 0);
        setCmStr((Math.round(cm * 10) / 10).toString());
      }
    }
    setUnits(next);
  };

  const calc = useMemo(() => {
    const age = clamp(toNum(ageStr), 0, 120);
    const weightKg =
      units === "metric"
        ? clamp(toNum(kgStr), 0, 400)
        : clamp(lbToKg(toNum(lbStr)), 0, 400);
    const heightCm =
      units === "metric"
        ? clamp(toNum(cmStr), 0, 260)
        : clamp(ftInToCm(toNum(ftStr), toNum(inStr)), 0, 260);

    const valid = age >= 14 && weightKg >= 25 && heightCm >= 120;
    const bmr = 10 * weightKg + 6.25 * heightCm - 5 * age + (sex === "male" ? 5 : -161);
    const act = ACTIVITY.find((a) => a.key === activity) || ACTIVITY[2];
    const g = GOALS.find((x) => x.key === goal) || GOALS[1];
    const tdee = bmr * act.mult;
    const target = tdee * (1 + g.adj);

    const proteinG = 1.8 * weightKg;
    const proteinKcal = proteinG * 4;
    const fatKcal = target * 0.25;
    const fatG = fatKcal / 9;
    const carbKcal = Math.max(0, target - proteinKcal - fatKcal);
    const carbG = carbKcal / 4;

    return {
      age,
      weightKg,
      heightCm,
      valid,
      bmr: Math.max(0, bmr),
      tdee: Math.max(0, tdee),
      target: Math.max(0, target),
      act,
      goalDef: g,
      proteinG,
      fatG,
      carbG,
      proteinKcal,
      fatKcal,
      carbKcal,
      shortfall: proteinKcal + fatKcal > target,
    };
  }, [ageStr, kgStr, cmStr, lbStr, ftStr, inStr, units, sex, activity, goal]);

  const w1 = Math.round(calc.weightKg * 10) / 10;
  const h1 = Math.round(calc.heightCm * 10) / 10;
  const bmrLine =
    sex === "male"
      ? `BMR = 10(${w1}) + 6.25(${h1}) − 5(${calc.age}) + 5 = ${fmt(calc.bmr)}`
      : `BMR = 10(${w1}) + 6.25(${h1}) − 5(${calc.age}) − 161 = ${fmt(calc.bmr)}`;
  const tdeeLine = `TDEE = ${fmt(calc.bmr)} × ${calc.act.mult} = ${fmt(calc.tdee)}`;
  const targetLine = `Target = ${fmt(calc.tdee)} × ${(1 + calc.goalDef.adj).toFixed(2)} = ${fmt(
    calc.target
  )} kcal`;

  /* ---------------- day totals ---------------- */
  const dayTotal = log.reduce(
    (a, m) => ({
      calories: a.calories + m.calories,
      protein_g: a.protein_g + m.protein_g,
      carbs_g: a.carbs_g + m.carbs_g,
      fat_g: a.fat_g + m.fat_g,
    }),
    { calories: 0, protein_g: 0, carbs_g: 0, fat_g: 0 }
  );
  const target = calc.valid ? calc.target : 0;
  const pct = target > 0 ? (dayTotal.calories / target) * 100 : 0;
  const over = target > 0 && dayTotal.calories > target;

  /* ================================================================ */
  return (
    <div
      className="plate-root min-h-screen w-full px-5 py-10 sm:px-8 lg:px-12"
      style={{ backgroundColor: C.paper, color: C.ink, fontFamily: SANS }}
    >
      <style>{`
        .plate-root .plate-focus:focus { outline: none; }
        .plate-root .plate-focus:focus-visible {
          outline: 2px solid ${C.accent};
          outline-offset: 2px;
        }
        .plate-root input.plate-range {
          -webkit-appearance: none;
          appearance: none;
          width: 100%;
          height: 22px;
          background: transparent;
          cursor: pointer;
        }
        .plate-root input.plate-range::-webkit-slider-runnable-track {
          height: 1px;
          background: ${C.rule};
        }
        .plate-root input.plate-range::-moz-range-track {
          height: 1px;
          background: ${C.rule};
        }
        .plate-root input.plate-range::-webkit-slider-thumb {
          -webkit-appearance: none;
          appearance: none;
          width: 15px;
          height: 15px;
          margin-top: -7px;
          border-radius: 999px;
          background: ${C.accent};
          border: 2px solid ${C.paper};
        }
        .plate-root input.plate-range::-moz-range-thumb {
          width: 15px;
          height: 15px;
          border-radius: 999px;
          background: ${C.accent};
          border: 2px solid ${C.paper};
        }
        .plate-root input.plate-range:focus-visible::-webkit-slider-thumb {
          box-shadow: 0 0 0 2px ${C.accent};
        }
        .plate-root select.plate-select {
          -webkit-appearance: none;
          appearance: none;
        }
      `}</style>

      <div className="mx-auto w-full" style={{ maxWidth: "1180px" }}>
        {/* ---------------- masthead ---------------- */}
        <header className="border-t pt-4" style={{ borderColor: C.ink }}>
          <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
            <p
              className="text-xs uppercase tracking-widest"
              style={{ color: C.muted, letterSpacing: "0.22em" }}
            >
              A kitchen notebook
            </p>
            <p className="text-xs" style={{ color: C.muted }}>
              Every figure here is an estimate, not a measurement.
            </p>
          </div>

          <div className="mt-6 flex flex-wrap items-end gap-x-8 gap-y-3">
            <h1
              className="text-6xl leading-none tracking-tight sm:text-7xl"
              style={{ fontFamily: SERIF, color: C.ink }}
            >
              Plate
            </h1>
            <p
              className="max-w-md pb-1 text-lg leading-snug"
              style={{ fontFamily: SERIF, color: C.inkSoft, fontStyle: "italic" }}
            >
              Photograph the meal, correct the portion, and set the day&rsquo;s number against your
              own arithmetic.
            </p>
          </div>
          <div className="mt-6" style={{ height: "2px", width: "84px", backgroundColor: C.accent }} />
        </header>

        {/* ---------------- two columns ---------------- */}
        <div className="mt-12 grid grid-cols-1 gap-x-12 gap-y-16 lg:grid-cols-2">
          {/* ============ LEFT: photograph ============ */}
          <section aria-labelledby="plate-photo-heading">
            <div id="plate-photo-heading">
              <Eyebrow numeral="I">The photograph</Eyebrow>
            </div>

            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              className="sr-only"
              onChange={(e) => void acceptFile(e.target.files?.[0])}
            />

            {/* drop zone / preview */}
            {!image ? (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  void acceptFile(e.dataTransfer.files?.[0]);
                }}
                className="mt-6"
              >
                <button
                  type="button"
                  onClick={() => fileRef.current?.click()}
                  className="plate-focus flex w-full flex-col items-start gap-4 border border-dashed px-6 py-14 text-left transition-colors duration-200"
                  style={{
                    borderColor: dragging ? C.accent : C.rule,
                    backgroundColor: dragging ? C.accentWash : "transparent",
                  }}
                >
                  <ImagePlus size={22} strokeWidth={1.5} style={{ color: C.accent }} aria-hidden />
                  <span className="text-xl tracking-tight" style={{ fontFamily: SERIF, color: C.ink }}>
                    Add a photo of the meal
                  </span>
                  <span className="text-sm" style={{ color: C.muted }}>
                    Click to browse, drag a file onto this panel, or paste from the clipboard with
                    Ctrl / Cmd + V.
                  </span>
                </button>

                <div className="mt-8 border-t pt-6" style={{ borderColor: C.rule }}>
                  <p
                    className="text-xs uppercase tracking-wider"
                    style={{ color: C.muted, letterSpacing: "0.12em" }}
                  >
                    Method
                  </p>
                  <ol className="mt-4">
                    {[
                      "The photograph goes to a vision model, which names the dish and breaks it into components.",
                      "It guesses grams. It cannot weigh anything, so you correct the portion with the slider or by editing any gram figure.",
                      "Corrected totals go into today's running list and sit against the target you work out on the right.",
                    ].map((line, i) => (
                      <li
                        key={i}
                        className="flex gap-4 border-b py-3 text-sm leading-relaxed"
                        style={{ borderColor: C.ruleSoft, color: C.inkSoft }}
                      >
                        <span className="tabular-nums" style={{ color: C.accent }}>
                          {i + 1}
                        </span>
                        <span>{line}</span>
                      </li>
                    ))}
                  </ol>
                </div>
              </div>
            ) : (
              <div className="mt-6 flex items-start gap-5">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={image.dataUrl}
                  alt="The meal you uploaded"
                  className="border object-cover"
                  style={{ borderColor: C.rule, width: "112px", height: "112px" }}
                />
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm" style={{ color: C.ink }}>
                    {image.name || "Pasted image"}
                  </p>
                  <p className="mt-1 text-xs tabular-nums" style={{ color: C.muted }}>
                    {image.mime.replace("image/", "").toUpperCase()} ·{" "}
                    {image.bytes < 1024 * 1024
                      ? `${Math.max(1, Math.round(image.bytes / 1024))} KB`
                      : `${(image.bytes / 1024 / 1024).toFixed(2)} MB`}
                  </p>
                  <div className="mt-4 flex flex-wrap items-center gap-4">
                    <button
                      type="button"
                      onClick={() => void runEstimate(image)}
                      disabled={phase === "loading"}
                      className="plate-focus inline-flex items-center gap-2 border px-4 py-2 text-sm transition-opacity duration-200"
                      style={{
                        backgroundColor: result ? "transparent" : C.accent,
                        borderColor: result ? C.rule : C.accent,
                        color: result ? C.inkSoft : "#FFFFFF",
                        opacity: phase === "loading" ? 0.55 : 1,
                        cursor: phase === "loading" ? "not-allowed" : "pointer",
                      }}
                    >
                      {phase === "loading" ? "Estimating…" : result ? "Estimate again" : "Estimate calories"}
                    </button>
                    <button
                      type="button"
                      onClick={clearPhoto}
                      className="plate-focus inline-flex items-center gap-1 text-sm underline underline-offset-4"
                      style={{ color: C.muted }}
                    >
                      <X size={13} strokeWidth={1.75} aria-hidden />
                      Remove
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* states */}
            <div className="mt-10">
              {phase === "loading" ? <Skeleton /> : null}

              {phase === "error" ? (
                <div className="border p-5" style={{ borderColor: C.accent, backgroundColor: C.accentWash }}>
                  <div className="flex items-start gap-3">
                    <AlertTriangle size={17} strokeWidth={1.6} style={{ color: C.accent }} aria-hidden />
                    <div className="flex-1">
                      <p className="text-sm font-medium" style={{ color: C.ink }}>
                        The estimate did not come back
                      </p>
                      <p className="mt-1 text-sm" style={{ color: C.inkSoft }}>
                        {error}
                      </p>
                      <div className="mt-4 flex flex-wrap gap-4">
                        {image ? (
                          <button
                            type="button"
                            onClick={() => void runEstimate(image)}
                            className="plate-focus inline-flex items-center gap-2 border px-3 py-1.5 text-sm"
                            style={{ borderColor: C.accent, color: C.accent }}
                          >
                            <RotateCcw size={13} strokeWidth={1.75} aria-hidden />
                            Try again
                          </button>
                        ) : null}
                        <button
                          type="button"
                          onClick={() => fileRef.current?.click()}
                          className="plate-focus text-sm underline underline-offset-4"
                          style={{ color: C.inkSoft }}
                        >
                          Use a different photo
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              ) : null}

              {phase === "ready" && !result ? (
                <p className="text-sm" style={{ color: C.muted }}>
                  Ready when you are — the photo has not been sent anywhere yet.
                </p>
              ) : null}

              {phase === "done" && result && noFood ? (
                <div className="border-t pt-6" style={{ borderColor: C.rule }}>
                  <h3 className="text-2xl tracking-tight" style={{ fontFamily: SERIF }}>
                    No food found in this photograph
                  </h3>
                  <p className="mt-2 max-w-prose text-sm" style={{ color: C.inkSoft }}>
                    {result.assumptions || "The image does not appear to contain a meal."}
                  </p>
                  <button
                    type="button"
                    onClick={() => fileRef.current?.click()}
                    className="plate-focus mt-5 inline-flex items-center gap-2 border px-3 py-1.5 text-sm"
                    style={{ borderColor: C.rule, color: C.ink }}
                  >
                    <ImagePlus size={13} strokeWidth={1.75} aria-hidden />
                    Try another photo
                  </button>
                </div>
              ) : null}

              {phase === "done" && result && scaled && !noFood ? (
                <div>
                  {/* headline */}
                  <div className="border-t pt-6" style={{ borderColor: C.ink }}>
                    <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
                      <h3 className="text-3xl leading-tight tracking-tight" style={{ fontFamily: SERIF }}>
                        {result.dish}
                      </h3>
                      <span
                        className="text-xs uppercase tracking-widest"
                        style={{
                          color: result.confidence === "low" ? C.accent : C.muted,
                          letterSpacing: "0.16em",
                        }}
                      >
                        {result.confidence} confidence
                      </span>
                    </div>

                    <div className="mt-5 flex flex-wrap items-end gap-x-8 gap-y-3">
                      <div>
                        <div className="text-5xl leading-none tabular-nums" style={{ color: C.ink }}>
                          <Num value={scaled.total.calories} />
                          <span className="ml-2 text-base" style={{ color: C.muted }}>
                            kcal
                          </span>
                        </div>
                        <p className="mt-2 text-xs tabular-nums" style={{ color: C.muted }}>
                          likely {fmt(scaled.total.calories * (1 - band))}–
                          {fmt(scaled.total.calories * (1 + band))} kcal · ±
                          {Math.round(band * 100)}%
                        </p>
                      </div>
                      <p className="pb-1 text-sm tabular-nums" style={{ color: C.inkSoft }}>
                        <Num value={scaled.total.grams} /> g on the plate
                      </p>
                    </div>

                    {result.assumptions ? (
                      <p
                        className="mt-5 max-w-prose border-l-2 pl-4 text-sm leading-relaxed"
                        style={{ borderColor: C.accent, color: C.inkSoft, fontStyle: "italic" }}
                      >
                        {result.assumptions}
                      </p>
                    ) : null}
                  </div>

                  {/* portion slider */}
                  <div className="mt-8 border-t pt-5" style={{ borderColor: C.rule }}>
                    <div className="flex items-baseline justify-between gap-4">
                      <FieldLabel htmlFor="plate-portion">Portion</FieldLabel>
                      <span className="text-sm tabular-nums" style={{ color: C.ink }}>
                        {portion.toFixed(2)}×
                      </span>
                    </div>
                    <input
                      id="plate-portion"
                      type="range"
                      min={0.25}
                      max={3}
                      step={0.05}
                      value={portion}
                      onChange={(e) => setPortion(parseFloat(e.target.value))}
                      className="plate-range plate-focus"
                      aria-label="Master portion multiplier"
                    />
                    <div className="flex items-center justify-between text-xs tabular-nums" style={{ color: C.muted }}>
                      <span>0.25×</span>
                      <span>3×</span>
                    </div>
                    <p className="mt-2 max-w-prose text-xs leading-relaxed" style={{ color: C.muted }}>
                      A photograph cannot see portion size. Nudge this until it matches what was
                      actually on the plate — every number below moves with it.
                    </p>
                    {portion !== 1 ? (
                      <button
                        type="button"
                        onClick={() => setPortion(1)}
                        className="plate-focus mt-3 text-xs underline underline-offset-4"
                        style={{ color: C.accent }}
                      >
                        Reset to 1.00×
                      </button>
                    ) : null}
                  </div>

                  {/* items table */}
                  <div className="mt-8">
                    <div
                      className="hidden grid-cols-12 gap-2 border-b pb-2 text-xs uppercase tracking-wider sm:grid"
                      style={{ borderColor: C.ink, color: C.muted, letterSpacing: "0.1em" }}
                    >
                      <div className="col-span-5">Item</div>
                      <div className="col-span-3">Grams</div>
                      <div className="col-span-2 text-right">Kcal</div>
                      <div className="col-span-2 text-right">P / C / F</div>
                    </div>
                    <div className="border-b sm:hidden" style={{ borderColor: C.ink }} />

                    {result.items.map((item, i) => {
                      const row = scaled.rows[i];
                      return (
                        <div
                          key={`${item.name}-${i}`}
                          className="grid grid-cols-12 items-center gap-x-2 gap-y-2 border-b py-3"
                          style={{ borderColor: C.ruleSoft }}
                        >
                          <div
                            className="col-span-12 pr-2 text-sm leading-snug sm:col-span-5"
                            style={{ color: C.ink }}
                          >
                            {item.name}
                          </div>
                          <div className="col-span-5 sm:col-span-3">
                            <div className="flex items-center gap-2">
                              <input
                                aria-label={`Grams of ${item.name}`}
                                inputMode="decimal"
                                value={gramEdits[i] ?? String(Math.round(item.grams))}
                                onChange={(e) =>
                                  setGramEdits((prev) => ({ ...prev, [i]: e.target.value }))
                                }
                                className="plate-focus w-16 border bg-transparent px-2 py-1 text-sm tabular-nums"
                                style={{ borderColor: C.rule, color: C.ink }}
                              />
                              <span className="text-xs" style={{ color: C.muted }}>
                                g
                              </span>
                            </div>
                            {portion !== 1 ? (
                              <p className="mt-1 text-xs tabular-nums" style={{ color: C.accent }}>
                                → {fmt(row.grams)} g
                              </p>
                            ) : null}
                          </div>
                          <div
                            className="col-span-4 text-right text-sm tabular-nums sm:col-span-2"
                            style={{ color: C.ink }}
                          >
                            <Num value={row.calories} />
                            <span className="ml-1 text-xs sm:hidden" style={{ color: C.muted }}>
                              kcal
                            </span>
                          </div>
                          <div
                            className="col-span-3 text-right text-xs tabular-nums sm:col-span-2"
                            style={{ color: C.muted }}
                          >
                            {fmt(row.protein_g)} / {fmt(row.carbs_g)} / {fmt(row.fat_g)}
                          </div>
                        </div>
                      );
                    })}

                    <div className="grid grid-cols-12 items-baseline gap-x-2 gap-y-2 py-4">
                      <div
                        className="col-span-12 text-sm uppercase tracking-wider sm:col-span-5"
                        style={{ color: C.muted, letterSpacing: "0.1em" }}
                      >
                        Total
                      </div>
                      <div className="col-span-5 text-sm tabular-nums sm:col-span-3" style={{ color: C.ink }}>
                        <Num value={scaled.total.grams} /> g
                      </div>
                      <div
                        className="col-span-4 text-right text-base tabular-nums sm:col-span-2"
                        style={{ color: C.ink }}
                      >
                        <Num value={scaled.total.calories} />
                      </div>
                      <div className="col-span-3 text-right text-xs tabular-nums sm:col-span-2" style={{ color: C.inkSoft }}>
                        {fmt(scaled.total.protein_g)} / {fmt(scaled.total.carbs_g)} /{" "}
                        {fmt(scaled.total.fat_g)}
                      </div>
                    </div>
                  </div>

                  <div className="mt-2 flex flex-wrap items-center gap-4">
                    <button
                      type="button"
                      onClick={logMeal}
                      className="plate-focus inline-flex items-center gap-2 px-4 py-2 text-sm transition-colors duration-200"
                      style={{ backgroundColor: justLogged ? C.ink : C.accent, color: "#FFFFFF" }}
                    >
                      {justLogged ? (
                        <Check size={14} strokeWidth={2} aria-hidden />
                      ) : (
                        <Plus size={14} strokeWidth={2} aria-hidden />
                      )}
                      {justLogged ? "Added to today" : "Log this meal"}
                    </button>
                    <p className="text-xs" style={{ color: C.muted }}>
                      Logs the numbers as shown, portion multiplier included.
                    </p>
                  </div>
                </div>
              ) : null}
            </div>
          </section>

          {/* ============ RIGHT: the arithmetic ============ */}
          <section
            aria-labelledby="plate-calc-heading"
            className="lg:border-l lg:pl-12"
            style={{ borderColor: C.rule }}
          >
            <div id="plate-calc-heading">
              <Eyebrow numeral="II">The arithmetic</Eyebrow>
            </div>

            <div className="mt-6 flex flex-wrap items-center justify-between gap-4">
              <p className="max-w-xs text-sm" style={{ color: C.inkSoft }}>
                Mifflin–St Jeor, then activity, then your goal.
              </p>
              <div style={{ width: "184px" }}>
                <Segmented
                  label="Unit system"
                  value={units}
                  onChange={switchUnits}
                  options={[
                    { key: "metric", label: "kg / cm" },
                    { key: "imperial", label: "lb / ft" },
                  ]}
                />
              </div>
            </div>

            <div className="mt-8 grid grid-cols-2 gap-x-5 gap-y-6">
              <div className="col-span-2">
                <FieldLabel>Sex used by the formula</FieldLabel>
                <Segmented
                  label="Sex used by the formula"
                  value={sex}
                  onChange={setSex}
                  options={[
                    { key: "female", label: "Female" },
                    { key: "male", label: "Male" },
                  ]}
                />
              </div>

              <div>
                <FieldLabel htmlFor="plate-age">Age</FieldLabel>
                <TextInput id="plate-age" value={ageStr} onChange={setAgeStr} suffix="yrs" />
              </div>

              <div>
                <FieldLabel htmlFor="plate-weight">Weight</FieldLabel>
                {units === "metric" ? (
                  <TextInput id="plate-weight" value={kgStr} onChange={setKgStr} suffix="kg" />
                ) : (
                  <TextInput id="plate-weight" value={lbStr} onChange={setLbStr} suffix="lb" />
                )}
              </div>

              <div className="col-span-2">
                <FieldLabel htmlFor="plate-height">Height</FieldLabel>
                {units === "metric" ? (
                  <TextInput id="plate-height" value={cmStr} onChange={setCmStr} suffix="cm" />
                ) : (
                  <div className="grid grid-cols-2 gap-3">
                    <TextInput id="plate-height" ariaLabel="Height in feet" value={ftStr} onChange={setFtStr} suffix="ft" />
                    <TextInput ariaLabel="Height in inches" value={inStr} onChange={setInStr} suffix="in" />
                  </div>
                )}
              </div>

              <div className="col-span-2">
                <FieldLabel htmlFor="plate-activity">Activity</FieldLabel>
                <div className="relative">
                  <select
                    id="plate-activity"
                    value={activity}
                    onChange={(e) => setActivity(e.target.value)}
                    className="plate-select plate-focus w-full border bg-transparent px-3 py-2 pr-9 text-sm"
                    style={{ borderColor: C.rule, color: C.ink }}
                  >
                    {ACTIVITY.map((a) => (
                      <option key={a.key} value={a.key}>
                        {a.label} — {a.note} (×{a.mult})
                      </option>
                    ))}
                  </select>
                  <ChevronDown
                    size={14}
                    strokeWidth={1.75}
                    aria-hidden
                    className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2"
                    style={{ color: C.muted }}
                  />
                </div>
              </div>

              <div className="col-span-2">
                <FieldLabel>Goal</FieldLabel>
                <Segmented
                  label="Goal"
                  value={goal}
                  onChange={setGoal}
                  options={GOALS.map((g) => ({ key: g.key, label: g.label }))}
                />
              </div>
            </div>

            {/* readout */}
            {!calc.valid ? (
              <div className="mt-10 border-t pt-6" style={{ borderColor: C.ink }}>
                <p className="text-sm" style={{ color: C.muted }}>
                  Fill in a plausible age, weight and height and the target will appear here.
                </p>
              </div>
            ) : (
              <div className="mt-10 border-t pt-6" style={{ borderColor: C.ink }}>
                <div className="flex flex-wrap items-end gap-x-10 gap-y-5">
                  <div>
                    <p
                      className="text-xs uppercase tracking-widest"
                      style={{ color: C.muted, letterSpacing: "0.16em" }}
                    >
                      Daily target
                    </p>
                    <div className="mt-2 text-6xl leading-none tabular-nums" style={{ color: C.ink }}>
                      <Num value={calc.target} />
                    </div>
                    <p className="mt-2 text-xs" style={{ color: C.muted }}>
                      kcal · {calc.goalDef.label.toLowerCase()}
                    </p>
                  </div>
                  <div className="flex gap-8">
                    <div>
                      <p className="text-xs uppercase tracking-widest" style={{ color: C.muted, letterSpacing: "0.16em" }}>
                        BMR
                      </p>
                      <p className="mt-2 text-2xl tabular-nums" style={{ color: C.inkSoft }}>
                        <Num value={calc.bmr} />
                      </p>
                    </div>
                    <div>
                      <p className="text-xs uppercase tracking-widest" style={{ color: C.muted, letterSpacing: "0.16em" }}>
                        TDEE
                      </p>
                      <p className="mt-2 text-2xl tabular-nums" style={{ color: C.inkSoft }}>
                        <Num value={calc.tdee} />
                      </p>
                    </div>
                  </div>
                </div>

                {/* the maths, shown */}
                <div
                  className="mt-7 overflow-x-auto border-l-2 py-1 pl-4 text-xs leading-relaxed tabular-nums"
                  style={{ borderColor: C.accent, color: C.inkSoft, fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" }}
                >
                  <div className="whitespace-nowrap">{bmrLine}</div>
                  <div className="whitespace-nowrap">{tdeeLine}</div>
                  <div className="whitespace-nowrap">{targetLine}</div>
                </div>

                {/* macros */}
                <div className="mt-8 grid grid-cols-3 border-t pt-5" style={{ borderColor: C.rule }}>
                  {[
                    { k: "Protein", g: calc.proteinG, kcal: calc.proteinKcal, note: "1.8 g/kg" },
                    { k: "Fat", g: calc.fatG, kcal: calc.fatKcal, note: "25% of kcal" },
                    { k: "Carbs", g: calc.carbG, kcal: calc.carbKcal, note: "remainder" },
                  ].map((m, i) => (
                    <div
                      key={m.k}
                      className={i === 0 ? "pr-4" : "px-4"}
                      style={{ borderLeft: i === 0 ? "none" : `1px solid ${C.ruleSoft}` }}
                    >
                      <p className="text-xs uppercase tracking-wider" style={{ color: C.muted, letterSpacing: "0.12em" }}>
                        {m.k}
                      </p>
                      <p className="mt-2 text-2xl tabular-nums" style={{ color: C.ink }}>
                        <Num value={m.g} />
                        <span className="ml-1 text-sm" style={{ color: C.muted }}>
                          g
                        </span>
                      </p>
                      <p className="mt-1 text-xs tabular-nums" style={{ color: C.muted }}>
                        {fmt(m.kcal)} kcal · {m.note}
                      </p>
                    </div>
                  ))}
                </div>

                {calc.shortfall ? (
                  <p className="mt-4 flex items-start gap-2 text-xs" style={{ color: C.accent }}>
                    <AlertTriangle size={13} strokeWidth={1.75} className="mt-px shrink-0" aria-hidden />
                    Protein and fat alone already exceed this target, so carbohydrates land at zero.
                    Ease the deficit or lower the protein figure.
                  </p>
                ) : null}

                <p className="mt-5 flex items-start gap-2 text-xs leading-relaxed" style={{ color: C.muted }}>
                  <Info size={13} strokeWidth={1.75} className="mt-px shrink-0" aria-hidden />
                  Predictive equations sit within roughly ±10% of measured metabolic rate for most
                  people. Treat this as a starting point and adjust from real-world weight change.
                </p>
              </div>
            )}
          </section>
        </div>

        {/* ---------------- day log ---------------- */}
        <section aria-labelledby="plate-log-heading" className="mt-20">
          <div id="plate-log-heading">
            <Eyebrow numeral="III">Today</Eyebrow>
          </div>

          {log.length === 0 ? (
            <div className="mt-6 border-t pt-8" style={{ borderColor: C.rule }}>
              <p className="text-xl tracking-tight" style={{ fontFamily: SERIF, color: C.inkSoft }}>
                Nothing logged yet.
              </p>
              <p className="mt-2 max-w-md text-sm" style={{ color: C.muted }}>
                Estimate a meal, correct the portion, then log it. The running total will sit against
                your target here.
              </p>
            </div>
          ) : (
            <div className="mt-6">
              <div className="border-t" style={{ borderColor: C.ink }}>
                {log.map((m) => (
                  <div
                    key={m.id}
                    className="flex items-baseline gap-3 border-b py-4 sm:gap-4"
                    style={{ borderColor: C.ruleSoft }}
                  >
                    <span className="w-14 shrink-0 text-xs tabular-nums" style={{ color: C.muted }}>
                      {m.at}
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="text-sm leading-snug" style={{ color: C.ink }}>
                        {m.dish}
                      </p>
                      <p className="mt-1 text-xs tabular-nums" style={{ color: C.muted }}>
                        {fmt(m.grams)} g · {m.confidence} confidence · {fmt(m.protein_g)} /{" "}
                        {fmt(m.carbs_g)} / {fmt(m.fat_g)} p/c/f
                      </p>
                    </div>
                    <span className="shrink-0 text-base tabular-nums" style={{ color: C.ink }}>
                      {fmt(m.calories)}
                    </span>
                    <button
                      type="button"
                      onClick={() => setLog((prev) => prev.filter((x) => x.id !== m.id))}
                      aria-label={`Remove ${m.dish} from today`}
                      className="plate-focus shrink-0 p-1"
                      style={{ color: C.muted }}
                    >
                      <Trash2 size={14} strokeWidth={1.6} aria-hidden />
                    </button>
                  </div>
                ))}
              </div>

              {/* total bar */}
              <div className="mt-8 flex flex-wrap items-end justify-between gap-6">
                <div>
                  <p className="text-xs uppercase tracking-widest" style={{ color: C.muted, letterSpacing: "0.16em" }}>
                    Logged today
                  </p>
                  <div className="mt-2 text-4xl leading-none tabular-nums" style={{ color: C.ink }}>
                    <Num value={dayTotal.calories} />
                    <span className="ml-2 text-sm" style={{ color: C.muted }}>
                      of {target > 0 ? fmt(target) : "—"} kcal
                    </span>
                  </div>
                </div>
                <p className="text-sm tabular-nums" style={{ color: over ? C.accent : C.inkSoft }}>
                  {target > 0
                    ? over
                      ? `${fmt(dayTotal.calories - target)} kcal over target`
                      : `${fmt(target - dayTotal.calories)} kcal remaining`
                    : "Set your stats above to see a target"}
                </p>
              </div>

              <div
                className="mt-4 w-full border"
                style={{ borderColor: C.rule, height: "10px", backgroundColor: C.paperDeep }}
              >
                <div
                  className="h-full transition-all duration-500 ease-out"
                  style={{
                    width: `${clamp(pct, 0, 100)}%`,
                    backgroundColor: over ? C.accent : C.ink,
                  }}
                />
              </div>
              <p className="mt-3 text-xs tabular-nums" style={{ color: C.muted }}>
                {fmt(dayTotal.protein_g)} g protein · {fmt(dayTotal.carbs_g)} g carbs ·{" "}
                {fmt(dayTotal.fat_g)} g fat · {log.length} meal{log.length === 1 ? "" : "s"}
              </p>
            </div>
          )}
        </section>

        <footer className="mt-20 border-t pt-5" style={{ borderColor: C.rule }}>
          <p className="max-w-2xl text-xs leading-relaxed" style={{ color: C.muted }}>
            Photo estimates are informed guesses from a single image: no photograph carries weight,
            oil, or what is underneath. Ranges widen as confidence drops. Nothing here is stored —
            reloading the page clears the day. Not medical advice.
          </p>
        </footer>
      </div>
    </div>
  );
}
