async function postJSON(url, payload){
  const res = await fetch(url, {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify(payload)
  });
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, data };
}

function num(v){
  if(v === "" || v === null || v === undefined) return 0;
  const x = Number(v);
  return Number.isFinite(x) ? x : 0;
}

function $(id){ return document.getElementById(id); }

function getVal(key){
  const numEl = $(key + "_num");
  const el = $(key);
  if(numEl) return num(numEl.value);
  return num(el?.value ?? 0);
}

function setVal(key, value){
  const v = (value === "" || value === null || value === undefined) ? 0 : value;

  const numEl = $(key + "_num");
  const el = $(key);

  if(el){
    el.value = String(v);
  }
  if(numEl){
    numEl.value = String(v);
  }
}

function escapeHtml(s){
  return String(s)
    .replaceAll("&","&amp;")
    .replaceAll("<","&lt;")
    .replaceAll(">","&gt;");
}

/* ---------- Label ภาษาไทย ---------- */
const JOB_FAMILY_TH = {
  0:"ซอฟต์แวร์",
  1:"ข้อมูล",
  2:"ดีไซน์",
  3:"ฝ่ายขาย",
  4:"การตลาด",
  5:"ปฏิบัติการ"
};

function jobFamilyThFromId(id){
  const k = Number(id);
  return (Number.isFinite(k) && JOB_FAMILY_TH[k] !== undefined) ? JOB_FAMILY_TH[k] : String(id);
}

// แสดง label เป็นไทยเป็นหลัก และใส่วงเล็บ label เดิม (ถ้ามี) เพื่อช่วยเทียบ
function jobFamilyHtmlLabel(label, id){
  const th = jobFamilyThFromId(id);
  const raw = String(label ?? "").trim();
  if(raw && raw !== "undefined" && raw !== "null"){
    if(raw !== th){
      return `${escapeHtml(th)} <span class="muted tiny">(${escapeHtml(raw)})</span>`;
    }
  }
  return escapeHtml(th);
}

function toast(msg){
  const t = $("toast");
  if(!t) return;
  t.classList.remove("hidden");
  t.innerHTML = escapeHtml(msg);
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => t.classList.add("hidden"), 2400);
}

function setLoading(isLoading){
  const btn = $("btnPredict");
  if(!btn) return;
  btn.disabled = isLoading;
  btn.textContent = isLoading ? "กำลังทำนาย..." : "ทำนาย";
}

/* ---------- Skill slider sync ---------- */
function syncRange(key){
  const rangeEl = $(key);
  const numEl = $(key + "_num");
  if(rangeEl && numEl){
    numEl.value = rangeEl.value;
  }
  updateDerived();
}

function syncNum(key){
  const rangeEl = $(key);
  const numEl = $(key + "_num");
  if(rangeEl && numEl){
    let v = num(numEl.value);
    v = Math.max(0, Math.min(100, v));
    numEl.value = String(v);
    rangeEl.value = String(v);
  }
  updateDerived();
}

window.syncRange = syncRange;
window.syncNum = syncNum;

/* ---------- Derived features (ตามเอกสาร) ---------- */
function updateDerived(){
  const salaryMin = getVal("salary_min");
  const salaryMax = getVal("salary_max");
  const years = getVal("min_years_exp");

  let avgSalary = 0;
  if(salaryMin > 0 && salaryMax > 0) avgSalary = (salaryMin + salaryMax) / 2;
  else avgSalary = Math.max(salaryMin, salaryMax, 0);

  const salaryPerYearExp = (avgSalary) / (years + 1);

  const req = getVal("requirements_count");
  const resp = getVal("responsibilities_count");
  const reqToResp = (resp > 0) ? (req / resp) : 0;

  const tech = getVal("tech_skill");
  const data = getVal("data_skill");
  const design = getVal("design_skill");
  const sales = getVal("sales_skill");
  const mkt = getVal("marketing_skill");
  const ops = getVal("ops_skill");

  const sumSkills = tech + data + design + sales + mkt + ops;
  const denom = req + resp;
  const skillDensity = (denom > 0) ? (sumSkills / denom) : 0;

  const sp = $("salary_per_year_exp");
  const rr = $("req_to_resp_ratio");
  const sd = $("skill_density");

  const md = $("manual_derived");
  const manual = !!(md && md.checked);

  if(sp) sp.value = String(round4(salaryPerYearExp));
  if(!manual){
    if(rr) rr.value = String(round4(reqToResp));
    if(sd) sd.value = String(round4(skillDensity));
  }
}

function round4(x){ return Math.round((Number(x) || 0) * 10000) / 10000; }
window.updateDerived = updateDerived;

/* ---------- Collect form ---------- */
function collectForm(){
  const payload = {
    seniority: getVal("seniority"),
    contract_type: getVal("contract_type"),
    region_code: getVal("region_code"),
    remote_flag: getVal("remote_flag"),
    edu_min: getVal("edu_min"),
    lang_req: getVal("lang_req"),

    min_years_exp: getVal("min_years_exp"),
    responsibilities_count: getVal("responsibilities_count"),
    requirements_count: getVal("requirements_count"),
    tools_mentioned: getVal("tools_mentioned"),

    tech_skill: getVal("tech_skill"),
    data_skill: getVal("data_skill"),
    design_skill: getVal("design_skill"),
    sales_skill: getVal("sales_skill"),
    marketing_skill: getVal("marketing_skill"),
    ops_skill: getVal("ops_skill"),

    salary_min: getVal("salary_min"),
    salary_max: getVal("salary_max"),

    salary_per_year_exp: num($("salary_per_year_exp")?.value ?? 0),
    req_to_resp_ratio: num($("req_to_resp_ratio")?.value ?? 0),
    skill_density: num($("skill_density")?.value ?? 0),

    complexity: getVal("complexity"),
    job_detail_text: ($("job_detail_text")?.value ?? "").trim(),
    // CHANGED: selected_track removed from payload (frontend no longer sends it)
  };

  return payload;
}

/* ---------- Probability bar chart ---------- */
function renderProbChart(probabilities, predictedId){
  const rows = Array.isArray(probabilities) ? probabilities.slice() : [];
  if(rows.length === 0) return "";

  rows.sort((a,b) => (Number(b.prob||0) - Number(a.prob||0)));

  const items = rows.map(r=>{
    const id = Number(r.id);
    const pct = Math.max(0, Math.min(100, (Number(r.prob || 0) * 100)));
    const pctTxt = (Math.round(pct * 10) / 10).toFixed(1) + "%";
    const isTop = (id === Number(predictedId));
    const colorClass = "c" + String(id);

    return `
      <div class="prob-item ${isTop ? "is-top" : ""}">
        <div class="prob-head">
          <div class="prob-name">${jobFamilyHtmlLabel(r.label, id)}</div>
          <div class="prob-pct">${pctTxt}</div>
        </div>
        <div class="prob-track">
          <div class="prob-fill ${colorClass}" style="width:${pct}%;"></div>
        </div>
      </div>
    `;
  }).join("");

  return `
    <div class="prob-wrap">
      <div class="prob-title">Prediction Probabilities</div>
      <div class="prob-items">${items}</div>
    </div>
  `;
}

/* ---------- Single Result ---------- */
function renderResult(r){
  const out = $("resultBox");
  if(!out) return;

  if(!r){
    out.className = "empty";
    out.innerHTML = `<div class="muted">ยังไม่มีผลลัพธ์ — กด “ทำนาย” เพื่อเริ่ม</div>`;
    return;
  }

  const badge = `
    <div class="badge">
      <span class="dot"></span>
      <b>${jobFamilyHtmlLabel(r.predicted_label, r.predicted_id)}</b>
      <span class="muted tiny">(id=${escapeHtml(r.predicted_id)})</span>
    </div>
  `;

  const confPct = (Number(r.confidence || 0) * 100).toFixed(2) + "%";
  const latMs = (Number(r.latency_ms || 0)).toFixed(1) + " ms";

  const probChartHtml = renderProbChart(r.probabilities, r.predicted_id);

  out.className = "";
  out.innerHTML = `
    <div class="result">
      ${badge}
      <div class="kpi-row">
        <div class="kpi-box">
          <div class="k">ความมั่นใจ</div>
          <div class="v">${confPct}</div>
        </div>
        <div class="kpi-box">
          <div class="k">เวลาในการตอบ (เซิร์ฟเวอร์)</div>
          <div class="v">${latMs}</div>
        </div>
      </div>

      ${probChartHtml}

        <div class="muted tiny">
          เวอร์ชันโมเดล: <b>${escapeHtml(r.model_version ?? "-")}</b>
        </div>
    </div>
  `;

    // Keep saved_id available internally (hidden field + data attribute), but do NOT display it
    try{
      out.dataset.savedId = String(r.saved_id ?? "");
      const hid = $("last_saved_id");
      if(hid) hid.value = String(r.saved_id ?? "");
    }catch(e){}
}

/* ---------- Compare Result (ROBUST) ---------- */
/**
 * ทำให้ฝั่งหน้าเว็บ “รับได้หลายรูปแบบ” ของ response
 * - single: {predicted_id, predicted_label, confidence, ...}
 * - compare: {results:[...]} หรือ {model_a:{...}, model_b:{...}} หรือ {A:{...},B:{...}} ฯลฯ
 * โดยพยายามหา object ที่ “เหมือนผลทำนาย” แบบ deep scan แล้ว normalize ให้เป็นรูปแบบเดียวกัน
 */
function looksLikePredictionCandidate(obj){
  if(!obj || typeof obj !== "object") return false;

  // direct keys
  if(("predicted_id" in obj) || ("predicted_label" in obj) || ("confidence" in obj) || ("latency_ms" in obj)) return true;
  if(("prediction_id" in obj) || ("prediction_label" in obj) || ("pred_id" in obj) || ("pred_label" in obj)) return true;
  if(("class_id" in obj) || ("class_label" in obj) || ("score" in obj)) return true;

  // nested "prediction"
  const p = obj.prediction;
  if(p && typeof p === "object"){
    if(("predicted_id" in p) || ("predicted_label" in p) || ("confidence" in p)) return true;
  }

  return false;
}

function _toNumberMaybe(v, fallback){
  if(v === "" || v === null || v === undefined) return fallback;
  const x = Number(v);
  return Number.isFinite(x) ? x : fallback;
}

function normalizeProbabilities(probs){
  if(!probs) return [];
  // dict: {label:prob} หรือ {id:prob}
  if(typeof probs === "object" && !Array.isArray(probs)){
    return Object.entries(probs).map(([k,v]) => ({
      id: k,
      label: k,
      prob: (() => {
        let p = _toNumberMaybe(v, 0);
        if(p > 1.0001) p = p / 100.0;
        return Math.max(0, Math.min(1, p));
      })()
    }));
  }

  if(!Array.isArray(probs)) return [];
  return probs.map(it => {
    if(!it || typeof it !== "object") return null;
    const id = it.id ?? it.class_id ?? it.index ?? it.key ?? it.label_id ?? it.predicted_id;
    const label = it.label ?? it.class_label ?? it.name ?? it.text ?? id;
    let p = it.prob ?? it.probability ?? it.p ?? it.score ?? it.value;
    p = _toNumberMaybe(p, 0);
    if(p > 1.0001) p = p / 100.0;
    p = Math.max(0, Math.min(1, p));
    return { id, label, prob: p };
  }).filter(Boolean);
}

function normalizeOneResult(obj){
  const base = (obj && typeof obj === "object") ? obj : {};
  const merged = (base.prediction && typeof base.prediction === "object")
    ? ({...base, ...base.prediction})
    : base;

  let pid = merged.predicted_id;
  if(pid === undefined) pid = merged.pred_id ?? merged.prediction_id ?? merged.class_id ?? merged.id;

  let pl = merged.predicted_label;
  if(pl === undefined) pl = merged.pred_label ?? merged.prediction_label ?? merged.class_label ?? merged.label ?? merged.name;

  let conf = merged.confidence;
  if(conf === undefined) conf = merged.conf ?? merged.score ?? merged.prob;
  conf = _toNumberMaybe(conf, 0);
  if(conf > 1.0001) conf = conf / 100.0;
  conf = Math.max(0, Math.min(1, conf));

  let lat = merged.latency_ms;
  if(lat === undefined) lat = merged.latency ?? merged.ms ?? merged.time_ms;
  lat = _toNumberMaybe(lat, 0);

  let mv = merged.model_version;
  if(mv === undefined) mv = merged.model ?? merged.version ?? merged.model_name ?? merged.model_id ?? merged.tag;

  let sid = merged.saved_id;
  if(sid === undefined) sid = merged.record_id ?? merged.history_id ?? merged.db_id ?? merged.saved;

  const probs = normalizeProbabilities(merged.probabilities ?? merged.probs ?? merged.class_probs ?? merged.all_probabilities);

  return {
    predicted_id: pid,
    predicted_label: pl,
    confidence: conf,
    latency_ms: lat,
    model_version: mv ?? "-",
    saved_id: sid ?? "-",
    probabilities: probs
  };
}

function deepCollectNormalizedResults(data){
  const out = [];
  const seen = new WeakSet();

  function walk(x, depth){
    if(!x || depth > 6) return;
    if(typeof x !== "object") return;

    if(seen.has(x)) return;
    seen.add(x);

    if(looksLikePredictionCandidate(x)){
      out.push(x);
    }

    if(Array.isArray(x)){
      for(const it of x) walk(it, depth + 1);
    }else{
      for(const v of Object.values(x)) walk(v, depth + 1);
    }
  }

  walk(data, 0);

  // normalize + de-dup
  const norm = [];
  const sigs = new Set();
  for(const r of out){
    const n = normalizeOneResult(r);

    // ต้องมีอย่างน้อย pred_id หรือ pred_label ถึงจะนับว่าเป็นผลทำนายจริง
    const hasCore = (n.predicted_id !== undefined && n.predicted_id !== null && String(n.predicted_id) !== "")
      || (String(n.predicted_label ?? "").trim() !== "");
    if(!hasCore) continue;

    const sig = `${String(n.model_version ?? "")}|${String(n.predicted_id ?? "")}|${String(n.predicted_label ?? "")}|${String(n.saved_id ?? "")}`;
    if(sigs.has(sig)) continue;
    sigs.add(sig);

    norm.push(n);
  }

  return norm;
}

function normalizeCompareResults(data){
  const list = deepCollectNormalizedResults(data);
  return (list.length >= 2) ? list : null;
}

function modelTagFromVersion(v){
  const s = String(v ?? "").trim();
  const m = s.match(/v(\d+(?:\.\d+)?)/i);
  if(m) return "v" + m[1];
  return s || "-";
}


function isModel2Version(v){
  const s = String(v ?? "").toLowerCase();
  // ตัวอย่าง: "model-v2.0", "v2.0", "train-2"
  return s.includes("v2") || s.includes("model-v2") || s.includes("train-2");
}

function pickModel2Result(results){
  const arr = Array.isArray(results) ? results : [];
  if(arr.length === 0) return null;

  // Prefer model v2.0 if possible
  let cand = arr.find(r => isModel2Version(r.model_version) || modelTagFromVersion(r.model_version).includes("v2"));
  if(!cand && arr.length >= 2) cand = arr[1];
  if(!cand) cand = arr[0];
  return cand;
}


function renderCompareResults(data){
  const out = $("resultBox");
  if(!out) return;

  const resultsAll = deepCollectNormalizedResults(data);
  const results = resultsAll.length >= 2 ? resultsAll : [];

  // ถ้าไม่เจอผลแบบ compare ให้ fallback เป็น single
  if(results.length < 2){
    const single = resultsAll[0] || normalizeOneResult(data);
    single.predicted_label = attachLabel(single.predicted_label, single.predicted_id);
    renderResult(single);
    return;
  }

  results.forEach(r => {
    r.predicted_label = attachLabel(r.predicted_label, r.predicted_id);
  });

  // เรียง v1 ก่อน v2 ถ้าเจอ
  results.sort((a,b)=>{
    const ta = modelTagFromVersion(a.model_version);
    const tb = modelTagFromVersion(b.model_version);
    if(ta === tb) return 0;
    if(ta.includes("v1") && tb.includes("v2")) return -1;
    if(ta.includes("v2") && tb.includes("v1")) return 1;
    return ta.localeCompare(tb);
  });

  const first = results[0];
  const allSame = results.every(r => String(r.predicted_id) === String(first.predicted_id));

  let deltaHtml = "";
  if(results.length >= 2){
    const a = results[0], b = results[1];
    const da = Number(a.confidence||0), db = Number(b.confidence||0);
    const delta = (db - da) * 100;
    const sign = delta >= 0 ? "+" : "";
    deltaHtml = `
      <div class="callout ${allSame ? "info" : "warn"}">
        <b>สรุปการเทียบ 2 โมเดล</b><br/>
        ${allSame ? "✅ ทำนายเหมือนกัน" : "⚠️ ทำนายต่างกัน"}<br/>
        ความมั่นใจต่างกัน: <b>${sign}${delta.toFixed(2)}%</b>
      </div>
    `;
  }

  const cardsHtml = results.slice(0, 2).map((r, idx)=>{
    const confPct = (Number(r.confidence || 0) * 100).toFixed(2) + "%";
    const latMs = (Number(r.latency_ms || 0)).toFixed(1) + " ms";
    const tag = modelTagFromVersion(r.model_version);
    const probChartHtml = renderProbChart(r.probabilities, r.predicted_id);

    const badge = `
      <div class="badge" style="margin-bottom:10px;">
        <span class="dot"></span>
        <b>${jobFamilyHtmlLabel(r.predicted_label, r.predicted_id)}</b>
        <span class="muted tiny">(id=${escapeHtml(r.predicted_id)})</span>
      </div>
    `;

    return `
      <div class="empty" data-saved-id="${escapeHtml(r.saved_id ?? "")}">
        <div class="muted tiny" style="margin-bottom:8px;">
          โมเดล ${idx+1}: <b>${escapeHtml(tag)}</b>
          <span class="muted tiny">• ${escapeHtml(r.model_version ?? "-")}</span>
        </div>

        ${badge}

        <div class="kpi-row">
          <div class="kpi-box">
            <div class="k">ความมั่นใจ</div>
            <div class="v">${confPct}</div>
          </div>
          <div class="kpi-box">
            <div class="k">เวลาในการตอบ (เซิร์ฟเวอร์)</div>
            <div class="v">${latMs}</div>
          </div>
        </div>

        ${probChartHtml}

      </div>
    `;
  }).join("");

  out.className = "";
  out.innerHTML = `
    <div class="result">
      ${deltaHtml}
      <div class="formgrid">
        ${cardsHtml}
      </div>
    </div>
  `;
}


/* ---------- Label helpers ---------- */
function attachLabelFromId(id){
  const m = { 0:"ซอฟต์แวร์",1:"ข้อมูล",2:"ดีไซน์",3:"ฝ่ายขาย",4:"การตลาด",5:"ปฏิบัติการ" };
  const k = Number(id);
  return m[k] ?? String(id);
}

function attachLabelIfMissing(label, id){
  const s = String(label ?? "").trim();
  if(s && s !== "undefined" && s !== "null") return s;
  return attachLabelFromId(id);
}

function attachLabel(s, id){
  return attachLabelIfMissing(s, id);
}


/* ---------- JD text helper (ช่วยให้ v2.0 ทำนายได้มั่นใจขึ้นเมื่อผู้ใช้ไม่ได้กรอกข้อความ) ---------- */
function suggestJdTextFromInputs(){
  const tech = getVal("tech_skill");
  const data = getVal("data_skill");
  const design = getVal("design_skill");
  const sales = getVal("sales_skill");
  const mkt = getVal("marketing_skill");
  const ops = getVal("ops_skill");

  const parts = [];
  if(tech >= 50) parts.push("Develop APIs, backend services, CI/CD, unit tests, code review, databases, system design.");
  if(data >= 50) parts.push("SQL, ETL, data modeling, analytics, dashboards, Python, metrics, A/B testing, data pipelines.");
  if(design >= 50) parts.push("UX/UI, wireframes, Figma, prototyping, design systems, accessibility, user research.");
  if(sales >= 50) parts.push("Outbound sales, CRM, lead qualification, pipeline management, negotiation, closing deals, account management.");
  if(mkt >= 50) parts.push("Campaigns, SEO, social media, content strategy, performance marketing, growth, conversion optimization.");
  if(ops >= 50) parts.push("Operations, process improvement, vendor management, scheduling, logistics, KPI tracking, procurement, coordination.");

  if(parts.length === 0) return "";
  return parts.join(" ");
}

/* ---------- Actions ---------- */
async function onPredict(){
  updateDerived();

  // ✅ ถ้าผู้ใช้ไม่ได้กรอก jd_text ให้ช่วยเติม keyword เพื่อให้โมเดล v2.0 ใช้ text ได้
  const jdEl = $("job_detail_text");
  if(jdEl && !String(jdEl.value || "").trim()){
    const suggested = suggestJdTextFromInputs();
    if(suggested){
      jdEl.value = suggested;
      toast("เติมคำอธิบายงานอัตโนมัติ เพื่อช่วยให้โมเดลทำนายได้ดีขึ้น");
    }
  }
  setLoading(true);
  const payload = collectForm();
  // DEBUG: show selected_track and job_detail_text length to help trace boost/gating issues
  try{
    console.debug("[APP DEBUG] payload.selected_track=", payload.selected_track, "job_detail_text_len=", (payload.job_detail_text||"").length, "answers_fields=", Object.keys(payload).length);
  }catch(e){ }
  const {ok, data} = await postJSON("/predict", payload);
  setLoading(false);

  if(!ok){
    const msg = data?.detail ? String(data.detail) : JSON.stringify(data);
    toast("ทำนายไม่สำเร็จ: " + msg);
    return;
  }

  // ✅ รองรับทั้ง 1 โมเดล และ compare (2 โมเดล) — robust
  const compareResults = normalizeCompareResults(data);
  if(compareResults){
    // ✅ แสดงแค่ “โมเดล 2” (v2.0) เท่านั้น (ซ่อนการเทียบ 2 โมเดลบนหน้า UI)
    const resultsAll = deepCollectNormalizedResults(data);
    const picked = pickModel2Result(resultsAll) || resultsAll[0] || normalizeOneResult(data);
    picked.predicted_label = attachLabel(picked.predicted_label, picked.predicted_id);
    renderResult(picked);
    toast("ทำนายสำเร็จ ✓ (โมเดล v2.0) บันทึกลงประวัติแล้ว");
    return;
  }

  // single (fallback: deep scan -> normalize)
  const list = deepCollectNormalizedResults(data);
  const single = list[0] || normalizeOneResult(data);
  single.predicted_label = attachLabel(single.predicted_label, single.predicted_id);
  renderResult(single);
  toast("ทำนายสำเร็จ ✓ บันทึกลงประวัติแล้ว");
}


function resetForm(){
  ["seniority","contract_type","region_code","remote_flag","edu_min","lang_req"].forEach(k=>{
    if($(k)) $(k).value = "0";
  });

  ["min_years_exp","responsibilities_count","requirements_count","tools_mentioned","salary_min","salary_max","complexity"].forEach(k=>{
    if($(k)) $(k).value = "0";
  });

  ["tech_skill","data_skill","design_skill","sales_skill","marketing_skill","ops_skill"].forEach(k=>{
    if($(k)) $(k).value = "0";
    if($(k + "_num")) $(k + "_num").value = "0";
  });

  if($("job_detail_text")) $("job_detail_text").value = "";
  updateDerived();
  renderResult(null);
  toast("รีเซ็ตเรียบร้อย");
}

async function copyPayload(){
  updateDerived();
  const payload = collectForm();
  try{
    await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
    toast("คัดลอก JSON แล้ว");
  }catch(e){
    toast("คัดลอกไม่ได้ (browser policy)");
  }
}

function autoFillComplexity(){
  updateDerived();

  const seniority = getVal("seniority");
  const tools = getVal("tools_mentioned");
  const years = getVal("min_years_exp");
  const reqToResp = num($("req_to_resp_ratio")?.value ?? 0);
  const skillDensity = num($("skill_density")?.value ?? 0);

  let c = 0;
  c += 1.2 * seniority;
  c += 0.08 * tools;
  c += 0.15 * years;
  c += 1.5 * reqToResp;
  c += 0.08 * skillDensity;

  c = Math.max(0, Math.min(10, c));
  if($("complexity")) $("complexity").value = String(round4(c));
  toast("Auto-fill complexity แล้ว");
}

/* ---------- Samples ---------- */
function fillExample(kind){
  const commonCodes = {
    seniority: 1, contract_type: 0, region_code: 0, remote_flag: 0, edu_min: 1, lang_req: 1,
    min_years_exp: 1, tools_mentioned: 6,
    responsibilities_count: 8, requirements_count: 8,
    salary_min: 20000, salary_max: 35000
  };

  const samples = {
    software: {
      ...commonCodes,
      tech_skill: 92, data_skill: 30, design_skill: 10, sales_skill: 5, marketing_skill: 10, ops_skill: 10,
      jd_text: "Develop APIs, backend services, CI/CD, unit tests, code review, Python/JavaScript, databases, system design."
    },
    data: {
      ...commonCodes,
      tech_skill: 40, data_skill: 92, design_skill: 10, sales_skill: 5, marketing_skill: 20, ops_skill: 10,
      jd_text: "SQL, dashboards, ETL, data modeling, BI, analytics, Python, metrics, A/B testing, data pipelines."
    },
    design: {
      ...commonCodes,
      tech_skill: 15, data_skill: 15, design_skill: 90, sales_skill: 5, marketing_skill: 40, ops_skill: 10,
      jd_text: "UX/UI, wireframes, Figma, design systems, user research, prototyping, accessibility, usability testing."
    },
    sales: {
      ...commonCodes,
      tech_skill: 10, data_skill: 20, design_skill: 5, sales_skill: 92, marketing_skill: 40, ops_skill: 15,
      jd_text: "Outbound sales, CRM, lead qualification, pipeline management, negotiate contracts, closing deals, account management."
    },
    marketing: {
      ...commonCodes,
      tech_skill: 10, data_skill: 35, design_skill: 40, sales_skill: 20, marketing_skill: 92, ops_skill: 10,
      jd_text: "Campaigns, SEO, social media, analytics, content strategy, performance marketing, growth, conversion optimization."
    },
    ops: {
      ...commonCodes,
      tech_skill: 10, data_skill: 35, design_skill: 5, sales_skill: 5, marketing_skill: 20, ops_skill: 92,
      jd_text: "Operations, process improvement, vendor management, scheduling, logistics, KPI tracking, procurement, coordination."
    }
  };

  const s = samples[kind];
  if(!s) return;

  ["seniority","contract_type","region_code","remote_flag","edu_min","lang_req"].forEach(k=>{
    if($(k) && s[k] !== undefined) $(k).value = String(s[k]);
  });

  ["min_years_exp","tools_mentioned","responsibilities_count","requirements_count","salary_min","salary_max"].forEach(k=>{
    if($(k) && s[k] !== undefined) $(k).value = String(s[k]);
  });

  ["tech_skill","data_skill","design_skill","sales_skill","marketing_skill","ops_skill"].forEach(k=>{
    if($(k) && s[k] !== undefined) $(k).value = String(s[k]);
    if($(k + "_num") && s[k] !== undefined) $(k + "_num").value = String(s[k]);
  });

  if($("job_detail_text")) $("job_detail_text").value = s.jd_text ?? "";

  updateDerived();
  const kindTh = ({software:"ซอฟต์แวร์",data:"ข้อมูล",design:"ดีไซน์",sales:"ฝ่ายขาย",marketing:"การตลาด",ops:"ปฏิบัติการ"})[kind] || kind;
  toast("เติมข้อมูล: " + kindTh);
}

window.fillExample = fillExample;

/* ---------- Auto updateDerived ---------- */
window.addEventListener("DOMContentLoaded", () => {
  const ids = [
    "salary_min","salary_max","min_years_exp",
    "requirements_count","responsibilities_count",
    "tech_skill","data_skill","design_skill","sales_skill","marketing_skill","ops_skill"
  ];

  ids.forEach(id=>{
    const el = $(id);
    const elNum = $(id + "_num");
    if(el) el.addEventListener("input", updateDerived);
    if(elNum) elNum.addEventListener("input", updateDerived);
  });

  // ✅ Allow manual override for derived fields (advanced)
  const md = $("manual_derived");
  if(md){
    const apply = () => {
      const manual = !!md.checked;
      const rr = $("req_to_resp_ratio");
      const sd = $("skill_density");
      [rr, sd].forEach(el => {
        if(!el) return;
        el.readOnly = !manual;
        if(el.classList) el.classList.toggle("readonly", !manual);
      });
      if(!manual) updateDerived(); // recalc when going back to auto
    };
    md.addEventListener("change", apply);
    apply(); // init
  }

  updateDerived();
});

window.onPredict = onPredict;
window.resetForm = resetForm;
window.copyPayload = copyPayload;
window.autoFillComplexity = autoFillComplexity;
