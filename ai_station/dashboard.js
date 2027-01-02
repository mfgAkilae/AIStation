  (() => {
    const $ = (id) => document.getElementById(id);
    const state = {
      data: null,
      catalog: [],
      selectedModel: "",
      view: "home",
      famFilter: "all",
      profileTab: "qwen4",
      catFilter: "all",
      onlyFits: false,
      onlyReady: false,
      search: "",
      chartWindow: 300,
      chartMetric: "gen",
      lastCatalogFetch: 0,
      planTimer: null,
      pollFailures: 0,
      settingsModelId: "",
      cmdIndex: 0,
      cmdItems: [],
      loadedVersion: "",
      suppressBye: false,
      updateRestarting: false,
      updateRestartTarget: "",
      updateRestartSince: 0,
      manualUpdateCheck: false,
      inspectModel: "",
      residencySig: "",
    };

    // Theme restore
    const savedTheme = localStorage.getItem("ai-station-theme");
    if (savedTheme === "light") document.documentElement.dataset.theme = "light";

    function toast(msg, tone = "info") {
      const stack = $("toastStack");
      const item = document.createElement("div");
      item.className = `toast-item ${tone}`;
      item.innerHTML = `<span class="toast-dot"></span><span>${esc(msg)}</span>`;
      stack.appendChild(item);
      while (stack.children.length > 4) stack.removeChild(stack.firstChild);
      if (typeof stack.showPopover === "function") {
        try {
          if (stack.matches(":popover-open")) {
            if (document.querySelector("dialog[open]")) {
              stack.hidePopover();
              stack.showPopover();
            }
          } else {
            stack.showPopover();
          }
        } catch (_) {}
      }
      setTimeout(() => {
        item.style.opacity = "0";
        item.style.transition = "opacity .2s";
        setTimeout(() => {
          item.remove();
          if (!stack.children.length && typeof stack.hidePopover === "function") {
            try {
              if (stack.matches(":popover-open")) stack.hidePopover();
            } catch (_) {}
          }
        }, 220);
      }, 2800);
    }

    function esc(s) {
      return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
    }

    function fmtCtx(n) {
      if (!n) return "—";
      if (n >= 1000000) return "1M";
      return Math.round(n / 1024) + "K";
    }

    async function api(path, opts) {
      const res = await fetch(path, opts);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.message || data.error || `HTTP ${res.status}`);
      return data;
    }

    let benchTimer, benchSeq = 0;
    async function benchAction(action, args = {}) {
      try {
        await api("/api/benchmark", {method:"POST", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({action,...args})});
        if (action === "fast" || action === "multi") {
          presetKey = "";
          toast("Measured preset saved", "good");
        }
      } catch (e) { toast(e.message, "bad"); }
      await refreshBench();
    }
    function benchResult(r) {
      const rate = (v, unit = "") => v == null ? "—" : esc(v) + unit;
      const c = r.comparison || {};
      const alerts = c.alerts?.length ? " · Regression: " + esc(c.alerts.join(", ")) : "";
      const outcomes = Object.values(r.checks);
      const scored = outcomes.filter(v => v != null).length;
      const unknown = outcomes.length - scored;
      const score = (scored ? outcomes.filter(Boolean).length + "/" + scored + " checks" : "No scored checks")
        + (unknown ? " · " + unknown + " unscored" : "");
      const tests = Object.entries(r.checks).map(([k,v]) => {
        const note = r.check_notes?.[k];
        const color = v == null ? "muted" : v ? "good" : "bad";
        return '<span style="color:var(--'+color+')">'+esc(k) + (v == null ? " —" : v ? " ✓" : " ✗") + (note ? " (" + esc(note) + ")" : "")+"</span>";
      }).join("");
      const quality = Object.entries(r.quality?.groups || {}).map(([group, values]) => {
        const scores = Object.values(values).filter(v => v != null);
        const tests = Object.entries(values).map(([k,v]) => esc(k) + (v == null ? " —" : v ? " ✓" : " ✗"));
        return "<p><strong>" + esc(group) + " " + scores.filter(Boolean).length + "/" + scores.length +
               "</strong> · " + tests.join(" · ") + "</p>";
      }).join("");
      const delta = ["decode","prefill","ttft","vram"].filter(k => c[k] != null)
        .map(k => k + " " + (c[k] > 0 ? "+" : "") + rate(c[k], "%")).join(" · ");
      const agent = r.agent?.rating;
      const agentDetails = agent ? '<p><strong>Agent · '+esc(agent.label)+' · '+agent.passed+'/'+agent.scored+
        ' scored · '+rate(agent.seconds," s per success")+'</strong></p><div class="bm-checks">'+
        Object.entries(r.agent.tasks).map(([k,t])=>'<span>'+esc(k)+(t.passed==null?" —":t.passed?" ✓":" ✗")+
          " · "+rate(t.seconds," s")+"</span>").join("")+'</div>' : "";
      const cyber = r.cyber;
      const cyberDetails = cyber ? '<p><strong>Cybersecurity · '+(cyber.overall==null?"—":esc(cyber.overall)+"%")+
        (cyber.rating?" ("+esc(cyber.rating)+")":"")+' · '+cyber.scored+'/'+cyber.total+' scored · Refusals '+
        cyber.refusals+' ('+esc(cyber.refusal_rate)+'%) · '+rate(cyber.seconds," s")+'</strong></p><div class="bm-checks">'+
        Object.values(cyber.suites||{}).map(st=>'<span>'+esc(st.short||st.label)+' '+(st.score==null?"—":esc(st.score)+"%")+
          (st.mad!=null?" · MAD "+esc(st.mad):"")+(st.refusals?" · "+st.refusals+" ref":"")+'</span>').join("")+'</div>' : "";
      const passed = outcomes.filter(Boolean).length;
      return `<details data-key="${esc(r.time)}"><summary>
        <span class="bm-id"><b title="${esc(r.model)}">${esc(bmName(r.model))}</b><small>${esc(r.build)} · ${fmtCtx(r.size)} · ${r.slots} slot(s) · ${new Date(r.time*1000).toLocaleDateString()}</small></span>
        <b>${rate(r.decode," t/s")}</b>
        <span class="bm-secondary">TTFT ${rate(r.ttft," s")}</span>
        <span class="bm-secondary" style="color:var(--${alerts || passed<scored ? "warn" : scored ? "good" : "muted"})">${cyber && cyber.overall!=null ? "Cyber "+esc(cyber.overall)+"%" : scored ? passed+"/"+scored+" checks" : "Unscored"}${alerts?" · Review":""}</span></summary>
        <strong>${esc(r.model)}</strong><p>${score} · ${rate(r.decode," t/s")} · TTFT ${rate(r.ttft," s")}${alerts}</p>
        <p>${new Date(r.time*1000).toLocaleString()} · ${esc(r.gpu)} · ${esc(r.engine)} · ${fmtCtx(r.context)} context · ${esc(r.config)}</p>
        <div class="bm-checks">${tests}</div>${quality}${agentDetails}${cyberDetails}
        <p>Input ${rate(r.inputs)} · Effective prefill ${rate(r.prefill," t/s")} · Visible ${rate(r.visible," s")} · Repeat TTFT ${rate(r.warm_ttft," s")} · Repeat cached ${rate(r.warm_cached)}
        · Draft acceptance ${rate(r.acceptance,"%")} · Parallel ${rate(r.parallel_tps," t/s")}</p>
        <p>Peak VRAM ${rate(r.vram," MiB")} · Minimum free per GPU ${rate(r.free," MiB")} · ${rate(r.efficiency," tokens/J")}</p>
        ${c.from ? "<p>vs " + esc(c.from) + " · " + delta + (alerts ? " · Review Settings → Engine Updates for rollback." : "") + "</p>" : ""}</details>`;
    }
    let bmData, bmLimit = 12;
    const bmSelection = new Set();
    const bmCyberSel = new Set();
    let bmCyberInit = false;
    function bmCyberSelected() {
      const order = (bmData?.cyber_catalog?.suites || []).map(s => s.id);
      return order.filter(id => bmCyberSel.has(id));
    }
    function bmCyberTaskCount() {
      const counts = new Map((bmData?.cyber_catalog?.suites || []).map(s => [s.id, s.count]));
      return bmCyberSelected().reduce((acc, id) => acc + (counts.get(id) || 0), 0);
    }
    function bmSyncCyberProfile() {
      const sel = bmCyberSelected();
      const profiles = bmData?.cyber_catalog?.profiles || [];
      const match = profiles.find(p => p.suites.length === sel.length && p.suites.every((id, i) => id === sel[i]));
      $("bmCyberProfile").value = match ? match.id : "custom";
      const mode = document.querySelector('input[name="bmMode"]:checked')?.value;
      if (mode === "cyber") {
        $("bmSizesLabel").textContent = "Cyber tasks";
        $("bmSizes").textContent = sel.length ? bmCyberTaskCount() + " tasks" : "Select suites";
      }
    }
    function bmCyberControls(d) {
      const cat = d.cyber_catalog;
      if (!cat) return;
      if (!bmCyberInit) {
        bmCyberInit = true;
        const defaults = d.cyber_suites?.length ? d.cyber_suites : (cat.profiles.find(p => p.id === cat.default_profile)?.suites || []);
        defaults.forEach(id => bmCyberSel.add(id));
        const prof = $("bmCyberProfile");
        prof.replaceChildren(...cat.profiles.map(p => new Option(p.label, p.id)), new Option("Custom selection", "custom"));
      }
      const box = $("bmCyberSuites");
      const key = JSON.stringify([cat.suites.map(s => s.id), [...bmCyberSel], d.running]);
      if (box.dataset.key !== key) {
        box.dataset.key = key;
        box.innerHTML = cat.suites.map(s => `<label title="${esc(s.label)} — ${esc(s.description)} (${esc(s.source)})">
          <input type="checkbox" value="${esc(s.id)}" ${bmCyberSel.has(s.id)?"checked":""} ${d.running?"disabled":""}>
          <span class="cy-name">${esc(s.short)}</span><small class="cy-meta">${s.count} tasks</small></label>`).join("");
      }
      $("bmCyberProfile").disabled = !!d.running;
      bmSyncCyberProfile();
    }
    function bmCyberResults(d) {
      const rows = [...(d.cyber_results || [])].sort((a, b) => (b.overall ?? -1) - (a.overall ?? -1));
      const panel = $("bmCyberPanel");
      panel.classList.toggle("hidden", !rows.length);
      if (!rows.length) return;
      $("bmCyberNote").textContent = rows.length + (rows.length === 1 ? " model" : " models") + " · Compare models tested on matching suites";
      $("bmCyberRows").innerHTML = rows.map(r => {
        const pills = Object.values(r.suites || {}).map(st => `<span>${esc(st.short || st.label)} ${st.score == null ? "—" : esc(st.score) + "%"}${st.mad != null ? " · MAD " + esc(st.mad) : ""}</span>`).join("");
        const refTone = (r.refusal_rate || 0) > 5 ? "var(--warn)" : "var(--good)";
        return `<div class="cyber-row">
          <span class="bm-id"><b title="${esc(r.model)}">${esc(bmName(r.model))}</b><small>${esc(r.origin === "localbench" ? "LocalBench import" : (r.build || "") + (r.gpu ? " · " + r.gpu.replace("|", " ") : ""))}</small></span>
          <b>${r.overall == null ? "—" : esc(r.overall) + "%"}${r.rating ? " · " + esc(r.rating) : ""}</b>
          <span style="color:${refTone}">Refusals ${esc(r.refusal_rate ?? 0)}%</span>
          <div class="cyber-pills">${pills}</div></div>`;
      }).join("");
    }
    function bmName(id) {
      const row = bmData.catalog?.[id];
      return row?.title || id;
    }
    function bmFiltered() {
      const terms = $("bmSearch").value.toLowerCase().trim().split(/\s+/);
      const engine = $("bmEngine").value;
      const selected = $("bmChosen").getAttribute("aria-pressed") === "true";
      return bmData.models.filter(id => {
        const m = bmData.catalog?.[id] || {};
        const text = [id,m.title,m.engine,m.quant].join(" ").toLowerCase();
        return (!engine || engine === m.engine) && (!selected || bmSelection.has(id)) && terms.every(t => text.includes(t));
      });
    }
    function bmControls() {
      const ids = bmFiltered(), count = bmSelection.size;
      const checked = ids.filter(id => bmSelection.has(id)).length;
      $("bmSelectedCount").textContent=count;
      $("bmCount").textContent = ids.length + " of " + bmData.models.length;
      $("bmChosen").textContent = "Selected · " + count;
      $("bmClear").disabled = !count || bmData.running;
      $("bmAll").disabled = !ids.length || bmData.running;
      $("bmAll").checked = !!checked && checked === ids.length;
      $("bmAll").indeterminate = !!checked && checked < ids.length;
      const mode = document.querySelector('input[name="bmMode"]:checked')?.value;
      const cyberEmpty = mode === "cyber" && !bmCyberSelected().length;
      $("benchRun").disabled = bmData.running || !count || cyberEmpty;
      $("benchRun").textContent = count ? (cyberEmpty ? "Select cybersecurity suites" : "Run benchmark · " + count + (count === 1 ? " model" : " models")) : "Select models to run";
    }
    function bmLibrary() {
      if (!bmData) return;
      const measured = new Map(Object.entries(bmData.speeds || {}));
      const top = Math.max(1,...measured.values());
      const box = $("benchModels"), offset = box.scrollTop;
      const ids = bmFiltered();
      box.innerHTML = ids.map(id => {
        const m = bmData.catalog?.[id] || {}, v = measured.get(id);
        const info = [m.live ? "Running" : "",m.quant, id.startsWith("local:") ? "Local GGUF" : ""].filter(Boolean).join(" · ");
        return `<label class="bm-row" title="${esc(id)}">
          <input type="checkbox" value="${esc(id)}" ${bmSelection.has(id)?"checked":""} ${bmData.running?"disabled":""}>
          <span class="bm-id"><b>${esc(bmName(id))}</b><small>${esc(info || id)}</small></span>
          <span class="bm-runtime">${esc(m.engine || "—")}</span>
          <span class="bm-speed">${v==null?"—":Number(v).toFixed(1)+'<i style="--portion:'+100*v/top+'%"></i>'}</span>
        </label>`;
      }).join("") || (bmData.models.length ? '<div class="bm-empty">No matches. <button class="bm-link" id="bmReset">Reset filters</button></div>' :
        '<div class="bm-empty">Install a model and its engine, then enable automatic placement.</div>');
      if ($("bmReset")) $("bmReset").onclick = bmResetFilters;
      box.scrollTop = offset;
      bmControls();
    }
    function bmResetFilters() {
      $("bmSearch").value = $("bmEngine").value = "";
      $("bmChosen").setAttribute("aria-pressed","false");
      bmLibrary();
    }
    function bmHistory() {
      if (!bmData) return;
      const rows = [...bmData.history], sort = $("bmSort").value;
      rows.sort((a,b) => sort === "ttft" ? (a.ttft ?? Infinity)-(b.ttft ?? Infinity) : (b[sort] ?? -1)-(a[sort] ?? -1));
      const box = $("benchRows");
      const open = new Set([...box.querySelectorAll("details[open]")].map(el => el.dataset.key));
      box.innerHTML = rows.slice(0,bmLimit).map(benchResult).join("") || '<div class="bm-empty">Run your first benchmark to compare results here.</div>';
      for(const row of box.querySelectorAll("details")) row.open=open.has(row.dataset.key);
      $("bmTotal").textContent = rows.length < bmData.runs ? "Latest " + rows.length + " of " + bmData.runs : rows.length + " runs";
      $("bmMore").classList.toggle("hidden",rows.length<=bmLimit);
    }
    function bmPresets() {
      const box = $("benchBest");
      box.replaceChildren();
      for(const [key,label,icon] of [["fast","Fastest","M13 2 4 14h7l-1 8 10-13h-8z"],["multi","Multi Agent","m12 3 10 5-10 5L2 8z M2 12l10 5 10-5 M2 16l10 5 10-5"]]) {
        const r = bmData[key];
        if (!r) continue;
        const metric = key==="fast" ? (r.ttft + 128/r.decode).toFixed(2)+" s / 128 tokens" : Number(r.parallel_tps).toFixed(1)+" t/s parallel";
        const el=document.createElement("article");
        el.className="panel bm-card";
        el.innerHTML=`<span class="bm-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${icon}"/></svg></span>
          <span class="bm-id"><strong>${label}</strong><b title="${esc(r.model)}">${esc(bmName(r.model))}</b><small>${metric} · ${r.slots} slot(s)</small></span>
          <button class="btn" aria-label="Save ${label} preset" title="Replace this preset’s tuning for Overview">Save preset</button>`;
        const btn = el.querySelector("button");
        btn.disabled=bmData.running;
        btn.onclick=()=>benchAction(key,{time:r.time});
        box.append(el);
      }
      box.classList.toggle("hidden",!box.childElementCount);
      box.style.gridTemplateColumns=box.childElementCount===1 ? "minmax(0,1fr)" : "";
    }
    function bmTuning(d) {
      const results=d.tuning||[], box=$("bmTuningRows");
      $("bmTuneEnabled").checked=!!d.tune_enabled;
      $("bmTuneEnabled").disabled=!!d.tuning_error || !d.models.length;
      $("bmTuneMode").disabled=!d.tune_enabled;
      if(!d.tune_enabled && $("bmTuneMode").checked) bmSetSuite("quick");
      $("bmTuneNote").textContent=d.tuning_error || (d.tune_enabled ?
        (d.running&&d.suite==="tune"?"Autotune in progress":"Idle trials enabled")+" · Agent suite" +
        (d.local_probes?" + "+d.local_probes+" LocalBench probes":" · No LocalBench probes installed")+
        " · Only matching hardware, builds and settings apply." :
        "Idle trials and automatic profile selection are paused for this session.");
      const key=JSON.stringify(results.map(r=>r.time));
      if(box.dataset.key===key) return;
      box.dataset.key=key;
      box.innerHTML=results.map((r,i)=>{
        const lines=Object.entries(r.winners).map(([goal,v])=>{
          const a=v.validation, s=v.shape, lb=!a.fields?"":a.local?" · LocalBench "+a.local+"/"+a.fields:" · LocalBench 0/"+a.fields+", no evidence";
          const spread=goal==="Multi Agent"?v.parallel_spread:v.latency_spread;
          const kept=JSON.stringify(v.patch)==="{}"?"Unchanged launch":"Beats the unchanged launch";
          const metric=goal==="Multi Agent"?v.parallel.toFixed(1)+" t/s total":goal==="Long Context"?
            v.tested_tokens+" input tokens":goal==="Desktop Friendly"?Math.round(v.free)+" MiB free":v.latency+" s / 128 tokens";
          const options=[s.kv_label,s.spec_type, s["--batch-size"]&&"Batch "+s["--batch-size"],
            s["--ubatch-size"]&&"Microbatch "+s["--ubatch-size"],s.cpu_layers!=null&&"CPU layers "+s.cpu_layers,
            s["--reasoning-budget"]&&"Reasoning "+s["--reasoning-budget"]].filter(Boolean).join(" · ");
          return '<div class="tune-result"><b>'+esc(goal)+'</b><span>'+v.slots+' slot(s) · '+fmtCtx(v.context)+
            '<small>'+esc(kept+(options?" · "+options:""))+'</small></span><span>'+esc(metric+(spread==null||goal==="Long Context"||goal==="Desktop Friendly"?"":" ±"+(50*spread).toFixed(1)+"%"))+'<small>Agent '+a.agent.passed+'/'+a.agent.scored+esc(lb)+'</small></span></div>';
        }).join("");
        const trials=r.trials.map(t=>'<small>'+esc(JSON.stringify(t.patch)==="{}"?"Baseline":JSON.stringify(t.patch))+
          ' · '+Number(t.decode).toFixed(1)+' t/s · '+t.latency+' s'+(t.samples?" (median of "+t.samples+(t.launches?", "+t.launches+" launches":"")+")":"")+' · '+t.quality+'/4 checks'+(t.ok?"":" · Rejected")+'</small>').join("");
        const failed=r.failed.map(f=>'<small>'+esc(JSON.stringify(f.patch))+' · '+esc(f.reason)+'</small>').join("");
        return '<details '+(i===0?"open":"")+'><summary><b>'+esc(bmName(r.scope.model))+'</b> · '+esc(r.scope.gpu)+' · '+
          esc(r.scope.build)+' · '+new Date(r.time*1000).toLocaleString()+'</summary>'+
          (lines||'<small>No configuration passed validation.</small>')+
          '<details><summary>Trial details · '+r.trials.length+' measured · '+r.failed.length+' skipped or failed</summary>'+trials+failed+'</details></details>';
      }).join("")||'<small>Choose Autotune to compare settings on the selected GPU. Validated profiles apply on compatible routed launches.</small>';
    }
    function bmSetSuite(suite) {
      const mode=Array.from($("bmModes").querySelectorAll("input")).find(r=>r.value===suite);
      if (!mode || mode.disabled) return;
      mode.checked=true;
      $("bmCyberBox").classList.toggle("hidden", suite !== "cyber");
      $("bmSizesLabel").textContent = suite === "cyber" ? "Cyber tasks" : suite === "tune" ? "Context search" : "Context tests";
      $("bmSizes").textContent=suite==="cyber" ? (bmCyberSelected().length ? bmCyberTaskCount()+" tasks" : "Select suites")
        : suite==="tune" ? "8K – 1M if supported" : suite==="full" ? "4K · 32K · 128K" : "4K";
      if (bmData) bmControls();
    }
    function bmStatus(d) {
      const issues=d.issues || [], n=issues.length, total=d.batch?.length || 0;
      const failed=[...new Set(issues.map(x=>x.model))].filter(id=>d.models.includes(id));
      $("bmStatus").classList.toggle("hidden",!d.running && !total && !d.errors.length && !d.skipped.length && d.progress==="Ready");
      $("bmStatus").dataset.error=!!d.errors.length;
      const frac = d.running && d.step_total > 0 ? Math.min(1, (d.step_done || 0) / d.step_total) : 0;
      const stepPct = d.running && d.step_total > 0 ? " (" + Math.round(100 * frac) + "%)" : "";
      $("benchProgress").textContent=d.progress + stepPct + (total ? " · "+d.finished+"/"+total+" models done" : "");
      $("bmMeter").classList.toggle("hidden",!d.running);
      $("bmMeter").max=total || 1;
      $("bmMeter").value=Math.min(total || 1, (d.finished || 0) + frac);
      $("bmRetry").classList.toggle("hidden",!failed.length || d.running);
      $("bmRetry").textContent="Retry failed ("+failed.length+")";
      $("bmRetry").onclick=()=>{
        if (d.suite === "cyber" && d.cyber_suites?.length) {
          bmCyberSel.clear();
          d.cyber_suites.forEach(id => bmCyberSel.add(id));
          bmCyberControls(d);
        }
        bmSetSuite(d.suite);
        bmRun(failed,true);
      };
      const details=$("bmIssues");
      const signature=JSON.stringify([issues,d.errors,d.skipped]);
      if (details.dataset.key===signature) return;
      details.dataset.key=signature;
      const messages = issues.map(x=>`<div class="bm-issue"><b title="${esc(x.model)}">${esc(bmName(x.model))} · ${esc(x.stage)}</b><span>${esc(x.message)}</span></div>`).join("");
      const extra=[...(n ? [] : d.errors),...d.skipped];
      details.innerHTML = n || extra.length ? `<details ${details.querySelector("details")?.open || n===1 ? "open":""}>
        <summary>${d.errors.length} errors · ${d.skipped.length} skipped · Show details</summary>${messages}
        ${extra.map(x=>"<p>"+esc(x)+"</p>").join("")}</details>` : "";
    }
    async function refreshBench() {
      const seq = ++benchSeq;
      clearTimeout(benchTimer);
      if (state.view !== "bench") return;
      try {
        const d = await api("/api/benchmark");
        if (seq !== benchSeq || state.view !== "bench") return;
        const prev = bmData;
        bmData=d;
        $("bmTuneMode").disabled=!d.tune_enabled;
        if (d.running && !prev?.running && d.batch) {
          if (d.suite === "cyber" && d.cyber_suites?.length) {
            bmCyberSel.clear();
            d.cyber_suites.forEach(id => bmCyberSel.add(id));
          }
          bmSetSuite(d.suite);
          bmSelection.clear();
          d.batch.forEach(id=>bmSelection.add(id));
        }
        for(const id of bmSelection) if (!d.models.includes(id)) bmSelection.delete(id);
        const engines=[...new Set(Object.values(d.catalog||{}).map(m=>m.engine).filter(Boolean))].sort();
        const filter=$("bmEngine");
        if (filter.dataset.options!==JSON.stringify(engines)) {
          const old=filter.value;
          filter.dataset.options=JSON.stringify(engines);
          filter.replaceChildren(new Option("All engines",""),...engines.map(x=>new Option(x,x)));
          if (engines.includes(old)) filter.value=old;
        }
        $("benchGpu").textContent=d.gpu ? "GPU " + d.gpu.replace("|"," · ") : "Automatic GPU";
        $("benchRun").classList.toggle("hidden",d.running);
        $("benchCancel").classList.toggle("hidden",!d.running);
        $("bmModes").disabled=d.running;
        $("benchRecheck").checked=d.recheck;
        $("benchQualify").checked=!!d.qualify;
        bmTuning(d);
        bmCyberControls(d);
        bmCyberResults(d);
        bmStatus(d);
        if (!prev || prev.running!==d.running || prev.tune_enabled!==d.tune_enabled || prev.history[0]?.time!==d.history[0]?.time || prev.gpu!==d.gpu ||
            JSON.stringify(prev.catalog)!==JSON.stringify(d.catalog)) {
          bmLibrary();bmPresets();bmHistory();
        }
        bmControls();
        if (d.running || d.tune_enabled) benchTimer=setTimeout(refreshBench,d.running?1500:10000);
      } catch(e) {
        if (seq !== benchSeq || state.view !== "bench") return;
        benchTimer = setTimeout(refreshBench, 1500);
        $("bmStatus").classList.remove("hidden");
        $("benchProgress").textContent=e.message;
        if (bmData) bmControls();
      }
    }
    function bmRun(models,retry=false) {
      if (!models.length || bmData?.running) return;
      if (retry) {
        bmSelection.clear();models.forEach(id=>bmSelection.add(id));
        bmResetFilters();
      }
      const mode=document.querySelector('input[name="bmMode"]:checked').value;
      const cyberSuites = mode === "cyber" ? bmCyberSelected() : undefined;
      if (mode === "cyber" && !cyberSuites.length) return;
      $("benchRun").disabled=$("bmRetry").disabled=true;
      benchAction("run",{models,full:mode==="full",quality:mode==="quality",agent:mode==="agent",tune:mode==="tune",cyber:mode==="cyber",...(cyberSuites?{cyber_suites:cyberSuites}:{})}).finally(()=>{
        $("bmRetry").disabled=false;
        if (bmData) bmControls();
      });
    }
    $("bmModes").onchange=e=>bmSetSuite(e.target.value);
    $("bmCyberProfile").onchange=e=>{
      const prof = (bmData?.cyber_catalog?.profiles || []).find(p => p.id === e.target.value);
      if (!prof) return;
      bmCyberSel.clear();
      prof.suites.forEach(id => bmCyberSel.add(id));
      bmCyberControls(bmData);
      bmControls();
    };
    $("bmCyberSuites").onchange=e=>{
      if (!e.target.matches('input[type="checkbox"]')) return;
      e.target.checked ? bmCyberSel.add(e.target.value) : bmCyberSel.delete(e.target.value);
      bmSyncCyberProfile();
      bmControls();
    };
    $("benchRefresh").onclick=refreshBench;
    $("bmTuneEnabled").onchange=e=>benchAction("tuning",{enabled:e.target.checked});
    $("benchQualify").onchange=e=>benchAction("qualify",{enabled:e.target.checked});
    $("benchRecheck").onchange=e=>benchAction("recheck",{enabled:e.target.checked});
    $("benchCancel").onclick=()=>benchAction("cancel");
    $("benchRun").onclick=()=>bmRun([...bmSelection]);
    $("bmSearch").oninput=$("bmEngine").onchange=bmLibrary;
    $("bmClear").onclick=()=>{bmSelection.clear();bmResetFilters();};
    $("bmChosen").onclick=()=>{const btn=$("bmChosen");btn.setAttribute("aria-pressed",btn.getAttribute("aria-pressed")!=="true");bmLibrary();};
    $("bmAll").onchange=e=>{for(const id of bmFiltered()) e.target.checked ? bmSelection.add(id) : bmSelection.delete(id);bmLibrary();};
    $("benchModels").onchange=e=>{
      if(!e.target.matches('input[type="checkbox"]')) return;
      e.target.checked ? bmSelection.add(e.target.value) : bmSelection.delete(e.target.value);
      if($("bmChosen").getAttribute("aria-pressed")==="true") bmLibrary(); else bmControls();
    };
    $("bmSort").onchange=()=>{bmLimit=12;bmHistory();};
    $("bmMore").onclick=()=>{bmLimit+=20;bmHistory();};

    let rtTimer, rtData, rtSeq=0;
    function rtBadge(label,tone="data") {
      return '<span class="rt-badge" style="color:var(--'+tone+')">'+esc(label)+'</span>';
    }
    function rtList(id,html) {
      const box=$(id);
      if (box.dataset.html===html) return;
      const expanded=new Set([...box.querySelectorAll("details[open]")].map(e=>e.dataset.id));
      const y=box.scrollTop;
      box.dataset.html=html;
      box.innerHTML=html;
      for(const row of box.querySelectorAll("details")) row.open=expanded.has(row.dataset.id);
      box.scrollTop=y;
    }
    function rtHistory() {
      const q=$("rtFilter").value.trim().toLowerCase();
      const items=(rtData?.decisions||[]).filter(r=>[r.selected,r.role,r.alias,r.outcome].join(" ").toLowerCase().includes(q));
      rtList("rtHistory",items.map(r=>{
        const where=r.gpus?.length?" · GPU "+r.gpus.join("+"):"";
        const when=new Date(r.time*1000).toLocaleTimeString();
        return '<details data-id="'+esc(r.time)+'"><summary><small>'+when+'</small><b>'+esc(r.alias)+' → '+esc(r.peer_model||r.selected||"—")+where+
          '</b>'+rtBadge(r.role||r.workload)+'<small>'+(r.seconds!=null?r.seconds+' s · ':"")+esc(r.outcome)+'</small></summary>'+
          '<p>'+esc(r.placement?.reason||"Configured inference peer")+' · ~'+r.context+' tokens · '+esc(r.priority)+' priority · attempt '+(r.attempt||1)+'</p>'+
          (r.candidates||[]).map(c=>'<p><b>'+esc(c.model)+'</b> · GPU '+c.gpu+' · cost '+c.cost+' · '+esc(c.reasons.join(" · "))+'</p>').join("")+'</details>';
      }).join("")||'<small>'+(q?"No matching requests.":"Use a station/ alias to see routing decisions here.")+'</small>');
    }
    function renderLiveRoutes(d) {
      rtData=d;
      $("rtState").textContent=d.automatic?"Live · updated "+new Date().toLocaleTimeString():"Start the automatic model pool to use routing.";
      const residents=d.residents||[], active=d.active||[], queue=d.queue||[];
      const hardware=(d.devices||[]).map(g=>{
        const models=residents.filter(m=>m.gpus.includes(g.index));
        const total=g.mem_total, used=total-g.mem_free, known=total>0&&g.mem_free!=null;
        const percent=known?Math.min(100,Math.max(0,100*used/total)):0;
        return '<article class="panel"><div class="rt-head"><small>GPU '+g.index+'</small>'+
          rtBadge(g.display_active?"Desktop · 1 GiB reserve":g.display_active==null?"Display unknown":"Compute")+'</div><h2>'+esc(g.name)+'</h2>'+
          '<div class="rt-head"><small>'+(known?(used/1024).toFixed(1)+' / '+(total/1024).toFixed(1)+' GiB VRAM':"VRAM unavailable")+
          '</small><small>'+(g.util==null?"":g.util+"% utilization")+'</small></div>'+
          '<div class="rt-track"><i style="width:'+percent+'%"></i></div>'+
          (models.map(m=>'<div class="rt-line"><b>'+esc(m.model)+'</b><small>'+(m.tuning?esc(m.tuning)+" · ":"")+fmtCtx(m.context)+' · '+m.active+'/'+m.slots+' slots in use</small></div>').join("")||'<small>No resident worker</small>')+'</article>';
      });
      const hosts=(d.peers||[]).map(p=>'<article class="panel"><div class="rt-head"><small>Remote host</small>'+rtBadge(p.state)+'</div><h2>'+
        esc(p.id)+'</h2><div class="rt-line"><b>'+esc(p.model)+'</b><small>'+p.active+'/'+p.slots+' slots in use</small></div><small>'+
        (p.overflow.length?'Overflow · '+esc(p.overflow.join(", ")):"Explicit requests only")+'</small></article>');
      rtList("rtDevices",hardware.concat(hosts).join(""));
      $("rtCounts").textContent=active.length+" routed · "+queue.length+" waiting in pool";
      rtList("rtActive",active.map(a=>'<div class="rt-line">'+rtBadge(a.role)+'<b>'+esc(a.alias)+' → '+esc(a.model||"Selecting worker")+'</b><small>'+a.seconds+' s</small></div>').join("")+
        queue.map(a=>'<div class="rt-line">'+rtBadge("Queued","warn")+'<b>'+esc(a.model)+'</b><small>'+a.seconds+' s</small></div>').join("")||'<small>No requests in flight.</small>');
      rtHistory();
      const models=[...(d.models||[])].sort((a,b)=>(b.agent?.passed||0)-(a.agent?.passed||0)||(b.localbench?.core||0)-(a.localbench?.core||0));
      rtList("rtRatings",models.map(m=>{
        const a=m.agent||{label:"Untested"};
        return '<div class="rt-line"><b>'+esc(m.id)+'</b><small>'+(m.localbench?"LocalBench Core "+m.localbench.core+"% · ":"")+
          (a.scored?a.passed+"/"+a.scored+" scored"+(a.seconds!=null?" · "+a.seconds+" s / success":""):"")+'</small>'+
          rtBadge(a.label,({Recommended:"good",Limited:"warn",Unsuitable:"bad"})[a.label]||"muted")+'</div>';
      }).join("")||'<small>No installed models.</small>');
    }
    async function refreshLiveRoutes() {
      clearTimeout(rtTimer);
      const seq=++rtSeq;
      if(state.view!=="routing") return;
      try {
        const d=await api("/api/routing");
        if(seq===rtSeq&&state.view==="routing") renderLiveRoutes(d);
      } catch(e) { $("rtState").textContent=e.message; }
      if(seq===rtSeq&&state.view==="routing") rtTimer=setTimeout(refreshLiveRoutes,2000);
    }
    $("rtFilter").oninput=rtHistory;
    $("rtBench").onclick=()=>setView("bench");
    const tabs = Array.from(document.querySelectorAll(".nav-tab"));
    function setView(v) {
      state.view = v;
      if (v === "bench") refreshBench();
      if (v === "routing") refreshLiveRoutes();
      if (v === "telemetry") refreshDecisions();
      for (const tab of tabs) {
        const on = tab.dataset.view === v;
        $(tab.id.replace("tab", "view")).classList.toggle("hidden", !on);
        tab.classList.toggle("active", on);
        tab.setAttribute("aria-selected", String(on));
      }
      if (state.data) {
        if (v === "home") renderHome(state.data);
        if (v === "studio") syncLoadSelectedButton();
        if (v === "telemetry") updateMonitor();
      }
      window.scrollTo(0,0);
    }
    tabs.forEach((tab, i) => {
      tab.onclick = () => setView(tab.dataset.view);
      tab.onkeydown = e => {
        if (!["ArrowLeft","ArrowRight"].includes(e.key)) return;
        const next = tabs[(i + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
        next.focus();
        next.click();
      };
    });
    for (const id of ["toggleRecommendations", "toggleProfiles"]) {
      const btn = $(id);
      btn.onclick = () => {
        const hidden = $(btn.getAttribute("aria-controls")).classList.toggle("hidden");
        btn.setAttribute("aria-expanded", String(!hidden));
      };
    }

    $("blades").innerHTML = Array.from({length: 13}, (_, i) =>
      `<path transform="rotate(${i * 360 / 13})" d="M-9-22Q-42-49-25-75Q-11-81 8-80Q-17-63 2-23Z"/>`
    ).join("");

    // Board names come from known PCI subsystem IDs or the driver.
    // Pick only bundled illustrations, never a path from the hardware payload.
    function gpuImage(card) {
      const name = (card?.name || card?.short_name || "").toUpperCase()
        .replace(/\((R|TM)\)|[®™]/g, "").replace(/[-_\s]+/g, " ").trim();
      if (card?.role === "integrated" || card?.discrete === false) return "chip";
      if (/\b(LAPTOP|MOBILE|MAX Q|NOTEBOOK|STRIX HALO|RYZEN AI MAX|GFX1151|80[456]0S|GB10|APU|INTEGRATED|IRIS|UHD|\d{3,4}M|[AB]\d{2,3}M)\b/.test(name)) {
        return "chip";
      }
      if (/\bRTX\s*5090\b/.test(name)) {
        const board = (card.board || name).toUpperCase();
        const variant = /\bSOLID\b/.test(board) ? "solid" : /\bTUF\b/.test(board) ? "tuf"
          : /\bASTRAL\b/.test(board) ? "astral" : "";
        if (variant) return (card.cooling ? "water-" : "rtx-") + "5090-" + variant;
        if (card.cooling) return "water-blackwell";
      }
      if (card?.cooling) {
        if (/\b(RADEON|RX|AMD)\b/.test(name) || card.vendor === "amd") return "water-radeon";
        if (/\b(GEFORCE|RTX|GTX)\b/.test(name)) return "water-geforce";
        return "water";
      }
      if (/\bARC\s*(PRO )?[AB]\d/.test(name)) return "arc";
      if (/\b(TESLA|INSTINCT|SERVER EDITION|[AVHBLP]\d{2,3}[AS]?|MI\d{2,3}[A-Z]*)\b/.test(name)) {
        return "compute";
      }
      if (/\b(RADEON (AI )?PRO|[WR][679]\d{3})\b/.test(name)) return "radeon-pro";
      if (/\b(QUADRO|RTX (PRO|[A-Z]\d{4}|\d000|4500|3500|2500))\b/.test(name)) return "quadro";
      if (/\b(GTX|TITAN [XV])/.test(name)) return "gtx";
      if (/\bRTX\s*[45]070\s*TI/.test(name)) return "geforce";
      if (/\bRTX\s*50/.test(name)) return "rtx-50";
      if (/\bRTX\s*40[789]/.test(name)) return "rtx-40";
      if (/\bRTX\s*30[89]/.test(name)) return "rtx-30";
      if (/\b(RTX\s*20|TITAN RTX)/.test(name)) return "rtx-20";
      if (/\bRTX\s*[34]0/.test(name)) return "geforce-dual";
      if (/\b(RX\s*([67]6|906)|GFX1(032|102))/.test(name)) return "radeon-dual";
      if (/\b(RX\s*9|GFX120)/.test(name)) return "rx-9000";
      if (/\b(RX\s*7|GFX110)/.test(name)) return "rx-7000";
      if (/\b(RX\s*6|GFX103)/.test(name)) return "rx-6000";
      return "";
    }

    // Each Core mask excludes the raised dividers and opaque jet cover.
    // The animation suggests motion in the open chambers. It does not
    // model hidden passages, pressure, or the split between parallel paths.
    const coreFlow = [
      "M397 153L440 253",
      "M392 305L359 313L346 284L309 290 M413 349L385 355L366 313",
      "M387 321L308 340 M411 357L384 393L352 400",
      "M518 281L545 275L533 242L565 233 M535 318L562 312L569 326L617 313",
      "M354 245L304 255 M267 280L322 414 M598 211L659 331",
      "M329 236L210 264Q198 267 204 281L272 449Q277 464 295 459L470 414",
      "M491 411L702 359Q745 350 728 324L645 177Q633 153 614 159L526 181L504 126",
    ].join(" ");
    const coreMasks = {
      "water-5090-solid": "scale(.5)",
      "water-5090-tuf": "scale(.5) matrix(.987 .01 0 1.029 -3 -24)",
      "water-5090-astral": "scale(.5) matrix(.938 .005 .02 .986 -10 -10)",
      "water-blackwell": "scale(.5)",
    };
    const flowRoutes = {
      "water-blackwell": [
        "M401 143L437 249 M426 306L343 320 M439 355L367 371L344 351",
        "M577 263L610 253L628 269 M593 318L660 305",
        "M358 225L231 248Q213 250 220 272L278 433Q286 455 310 450L484 415",
        "M527 407L790 354Q812 351 800 328L737 178Q729 162 707 168L647 177L540 193L519 119",
      ].join(" "),
      "water-geforce": "M193 83L193 132M192 90L191 111L140 118Q132 120 125 135L111 152L111 192Q111 213 135 210L152 207L163 215L263 196L279 186L359 172Q377 169 376 151Q376 132 359 136L304 147Q285 152 285 135Q285 120 304 118L359 108Q376 105 376 90Q375 74 357 79L282 92L272 86L235 93L235 129",
      "water-radeon": "M224 80L224 111Q224 124 201 126Q182 129 182 144L182 191M189 189L276 180Q298 178 298 160L298 133Q298 117 280 116Q269 115 269 99L269 72M286 87L387 77Q407 76 405 92Q405 106 388 107L356 111Q335 112 335 128Q335 144 354 140L384 137Q404 135 402 150Q402 163 386 165L346 169Q337 169 326 185Q320 196 306 197L233 208",
      water: "M242 95L195 103Q178 104 178 121Q178 138 158 141L133 145Q124 146 124 162L124 208Q124 225 145 220L367 184Q394 180 390 157M331 179L329 136Q328 113 345 111L380 105Q396 102 393 83Q392 70 375 73L265 91",
    };

    function renderGpuArt(card) {
      const art = $("gpuArt");
      const image = gpuImage(card);
      const flow = card?.flow_lph;
      const overlay = $("gpuFlow");
      const core = coreMasks[image];
      const route = flowRoutes[image] || (core && coreFlow);
      overlay.classList.toggle("hidden", !route);
      overlay.classList.toggle("stopped", flow === 0);
      const period = Number.isFinite(flow) && flow > 0 ? Math.min(4, Math.max(.35, 90 / flow)) : 1.2;
      overlay.style.setProperty("--period", period + "s");
      if (art.dataset.image === image && art.hidden === !card) return;
      overlay.dataset.design = image;
      overlay.classList.toggle("core", !!core);
      const layer = $("waterLayer");
      layer.setAttribute("transform", core || "");
      if (core) layer.setAttribute("mask", image === "water-blackwell" ? "url(#refCavity)" : "url(#coreCavity)");
      else layer.removeAttribute("mask");
      $("flowRoute").setAttribute("d", route || "");
      art.hidden = !card;
      art.dataset.image = image;
      const photo = $("gpuPhoto");
      photo.classList.add("hidden");
      if (image) photo.src = "/gpu-images/" + image + ".webp";
      else photo.removeAttribute("src");
    }

    $("gpuPhoto").onload = () => $("gpuPhoto").classList.remove("hidden");
    $("explainPreset").onclick = () => {
      const hidden = $("presetInfo").classList.toggle("hidden");
      $("explainPreset").setAttribute("aria-expanded", String(!hidden));
    };
    $("openMonitor").onclick = () => setView("telemetry");
    $("homeCopy").onclick = () => $("btnCopyApi").click();

    // Refresh on hardware, setup or settings changes. A delayed preview for the old GPU must never win.
    let presetKey = "", previewSeq = 0, previewTime = 0, preset = null, applying = false;
    let workload = "gpu_auto";
    function presetCacheKey(d, p = preset) {
      return JSON.stringify([
        d.gpu?.index,
        d.gpu?.name,
        workload,
        d.active_model_id,
        d.recommendation?.model_id,
        p?.model_id || "",
        d.setup?.state,
        d.server.state,
        d.settings?.model_settings?.[d.recommendation?.model_id],
        p?.model_id ? d.settings?.model_settings?.[p.model_id] : null,
        state.residencySig,
        d.settings?.values?.pool_reserve_mib,
        d.settings?.values?.second_gpu,
        d.settings?.values?.backend,
      ]);
    }
    async function refreshPreset(d) {
      const reqKey = presetCacheKey(d, preset);
      if (reqKey === presetKey && Date.now() - previewTime < (preset?.pending ? 1000 : 10000)) return;
      if (reqKey !== presetKey) preset = null;
      presetKey = reqKey;
      previewTime = Date.now();
      const seq = ++previewSeq;
      try {
        const data = await api("/api/presets?preset=" + encodeURIComponent(workload));
        if (seq !== previewSeq) return;
        preset = data.gpu_preset;
        if (presetKey === reqKey) presetKey = presetCacheKey(d, preset);
      } catch (e) {
        if (seq !== previewSeq) return;
        preset = {ok: false, error: "Could not check the preset. " + e.message};
      }
      renderPreset(state.data);
    }

    function presetSummary(model, plan) {
      const memory = plan.split ? "GiB VRAM across 2 GPUs" : "GiB VRAM";
      return `${model}  ·  ${fmtCtx(plan.context)} context  ·  ${plan.slots || 1} slot${plan.slots > 1 ? "s" : ""}  ·  ~${plan.needed_gib} ${memory}`;
    }

    const editor = $("presetEditor");
    let editing = null, savingTuning = false;
    function closeTuning() {
      editing = null;
      editor.classList.add("hidden");
      $("presetActions").classList.remove("hidden");
    }
    $("cancelTuning").onclick = closeTuning;
    $("editTuning").onclick = async () => {
      const current = preset;
      const selected = workload;
      if (!current?.gpu) return;
      if (!state.catalog.length) await refreshCatalog();
      if (workload !== selected || preset?.gpu !== current.gpu || applying) return;
      if (!state.catalog.length) return toast("Model catalog unavailable. Try again.", "bad");
      editing = {preset: selected, gpu: current.gpu};
      const tuning = current.tuning || {};
      const model = $("tuneModel");
      model.replaceChildren(new Option("Recommended for this GPU", ""));
      for (const item of state.catalog) model.add(new Option(item.title || item.short || item.id, item.id));
      if (tuning.model && !state.catalog.some(item => item.id === tuning.model)) {
        model.add(new Option("Unavailable: " + tuning.model, tuning.model));
      }
      model.value = tuning.model || "";
      const slots = $("tuneSlots");
      slots.replaceChildren(new Option("Recommended", ""));
      for (let n = selected === "gpu_multi" ? 2 : 1; n <= 8; n++) slots.add(new Option(String(n), String(n)));
      slots.value = tuning.slots || "";
      $("tuneContext").value = tuning.context_size || "";
      $("tuneError").textContent = "";
      $("presetActions").classList.add("hidden");
      editor.classList.remove("hidden");
      model.focus({preventScroll: true});
    };
    async function saveTuning(tuning) {
      if (!editing || savingTuning) return;
      const target = editing;
      savingTuning = true;
      for (const field of editor.elements) field.disabled = true;
      try {
        await api("/api/preset/tuning", {
          method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({...target, tuning}),
        });
        if (editing !== target) return;
        closeTuning();
        presetKey = "";
        refreshPreset(state.data);
        toast(Object.keys(tuning).length ? "Preset saved for this GPU" : "Preset reset", "good");
      } catch (e) {
        if (editing === target) $("tuneError").textContent = e.message;
      } finally {
        savingTuning = false;
        for (const field of editor.elements) field.disabled = false;
        renderPreset(state.data);
      }
    }
    editor.onsubmit = e => {
      e.preventDefault();
      const tuning = {};
      if ($("tuneModel").value) tuning.model = $("tuneModel").value;
      if ($("tuneSlots").value) tuning.slots = Number($("tuneSlots").value);
      if ($("tuneContext").value) tuning.context_size = Number($("tuneContext").value);
      saveTuning(tuning);
    };
    $("resetTuning").onclick = () => saveTuning({});

    $("workloads").onclick = e => {
      const button = e.target.closest("button[data-preset]");
      if (!button || applying) return;
      if (workload !== button.dataset.preset) closeTuning();
      workload = button.dataset.preset;
      if (!state.data) return;
      refreshPreset(state.data);
      renderPreset(state.data);
    };

    function renderPreset(d) {
      const card = d.gpu, srv = d.server;
      const btn = $("runPreset");
      if (editing && editing.gpu !== `${card?.index}|${card?.name}`) closeTuning();
      $("editTuning").disabled = applying || savingTuning || !preset?.gpu || !!preset.pending;
      $("editTuning").textContent = Object.keys(preset?.tuning || {}).length ? "Edit custom preset" : "Tune preset";
      renderGpuArt(card);
      $("gpuName").textContent = card?.short_name || card?.name || "GPU unavailable";
      const cooling = card?.cooling;
      $("gpuCooling").classList.toggle("hidden", !cooling);
      $("gpuCoolingText").textContent = !cooling ? "" : [
        cooling === "sensor" ? "Water-cooled" : "Likely water-cooled",
        Number.isFinite(card.coolant_temp) && `Coolant ${card.coolant_temp} °C`,
        Number.isFinite(card.flow_lph) ? `${card.flow_lph} L/h` : "Illustrative flow",
      ].filter(Boolean).join("  ·  ");
      $("gpuCooling").classList.toggle("stopped", card?.flow_lph === 0);
      $("gpuCooling").title = cooling === "loop" ? "Shared loop sensor. No active GPU fan detected."
        : cooling === "sensor" ? "A coolant sensor is associated with this GPU."
        : "Estimated from sustained load. Missing fan data can also indicate a sensor or fan issue.";
      $("homeHardware").textContent = [
        card?.board,
        card?.mem_total && `${(card.mem_total / 1024).toFixed(1)} GiB VRAM`,
        d.host?.ram_total_gib && `${d.host.ram_total_gib} GiB RAM`,
        d.host?.cpu_cores && `${d.host.cpu_cores} CPU threads`,
      ].filter(Boolean).join("   ·   ");
      const loadedList = d.residency?.loaded || [];
      const loadedOnCard = loadedList.filter((x) => !card || card.index == null || !x.gpus?.length || x.gpus.includes(card.index));
      const matchedLoaded = preset?.ok && loadedOnCard.find((x) =>
        x.state === "running" && x.model === preset.model_id
        && (!x.context || x.context === preset.plan.context)
        && (!x.slots || x.slots === (preset.plan.slots || 1))
      );
      const running = srv.state === "running";
      const inUse = Boolean(preset?.ok && (
        (matchedLoaded && preset.configured)
        || (running && preset.configured && srv.model_id === preset.model_id
            && srv.plan?.context === preset.plan.context && (srv.plan.slots || 1) === (preset.plan.slots || 1))
      ));
      const anyStarting = srv.state === "starting" || srv.state === "stopping" || loadedList.some((x) => x.state === "starting");
      const blocked = applying || d.setup?.state === "running" || anyStarting;
      for (const button of $("workloads").children) {
        button.setAttribute("aria-pressed", String(button.dataset.preset === workload));
        button.disabled = applying || savingTuning;
      }
      const plan = preset?.plan || {};
      $("autoPlan").textContent = preset?.ok
        ? presetSummary(preset.model_short, plan)
        : (preset?.error || "Checking available memory…");
      $("presetInfo").textContent = preset?.ok
        ? [preset.mode, preset.summary, ...(plan.warnings || []), preset.fallback ? preset.reason : workload === "gpu_auto" && !preset.tuning?.model && d.recommendation?.reason].filter(Boolean).join(" · ")
        : "You can also browse models and adjust settings in Models.";
      const otherOnCard = loadedOnCard.some((x) => x.state === "running" && x.model !== preset?.model_id);
      const replaceNote = d.residency?.enabled
        ? (otherOnCard ? "Idle models on this GPU will be parked in RAM if needed." : "")
        : (running ? "Starting this preset replaces the current session." : "");
      $("presetNotice").textContent = preset?.ok && !inUse
        ? [preset.fallback ? "Selected an alternative that fits your GPU." : "",
           replaceNote,
           d.settings?.model_settings?.[preset.model_id] && !preset.configured ? "This updates saved tuning for this model." : ""].filter(Boolean).join(" ") : "";
      btn.disabled = blocked || !preset || preset.pending || state.pollFailures >= 2;
      btn.textContent = applying ? "Applying…" : d.setup?.state === "running" ? "Downloading…" :
        blocked ? "Please wait…" : !preset || preset.pending ? "Checking preset…" : !preset.ok ? "Browse models" :
        inUse ? "Open telemetry" : preset.ready ? ((otherOnCard || running) ? "Switch to preset" : "Start preset") :
        preset.missing_gb ? `Download ${preset.missing_gb} GB & start` : "Install & start";
      btn.dataset.action = inUse ? "monitor" : !preset?.ok ? "models" : "start";
      $("openMonitor").classList.toggle("hidden", Boolean(inUse));
    }

    $("runPreset").onclick = async () => {
      const action = $("runPreset").dataset.action;
      if (action === "monitor") {
        if (preset?.model_id) {
          state.inspectModel = modelResidency(state.data, preset.model_id).loadedEntry?.id || preset.model_id;
        }
        setView("telemetry");
        pollState();
        return;
      }
      if (action === "models") return setView("studio");
      if (!preset?.ok || applying) return;
      const {gpu, model_id, missing_gb, ready} = preset;
      applying = true;
      renderPreset(state.data);
      try {
        const result = await api("/api/preset", {
          method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({preset: workload, load: true, auto_download: !ready,
            expected: {id: workload, gpu, model_id, missing_gb, ready, tuning: preset.tuning}}),
        });
        if (!result.loaded) throw new Error(result.message || "Could not start preset");
        state.selectedModel = result.model_id;
        state.inspectModel = result.model_id;
        toast(result.message, "good");
        setView("telemetry");
      } catch (e) {
        toast(e.message, "bad");
      } finally {
        applying = false;
        presetKey = "";
        await pollState();
        refreshCatalog(true);
      }
    };

    function fmtGiB(bytes) {
      if (!bytes) return "0.0 GiB";
      return (bytes / (1024 ** 3)).toFixed(1) + " GiB";
    }

    function renderMemoryStrip(d) {
      const res = d.residency || {};
      const loaded = res.loaded || [];
      const parked = res.parked || [];
      const box = $("memoryStrip");
      if (!res.enabled || (!loaded.length && !parked.length)) {
        box.classList.add("hidden");
        return;
      }
      box.classList.remove("hidden");
      const ramSummary = res.ram_used_bytes > 0
        ? (res.ram_limit_bytes ? `${fmtGiB(res.ram_used_bytes)} / ${(res.ram_limit_bytes / (1024 ** 3)).toFixed(0)} GiB RAM parked` : `${fmtGiB(res.ram_used_bytes)} RAM parked`)
        : (res.available_count ? `${res.available_count} models ready on demand` : "");
      $("memoryRamSummary").textContent = ramSummary;
      $("btnFreeAllRam").classList.toggle("hidden", !parked.length && !res.ram_used_bytes);
      const rows = [
        ...loaded.map((item) => {
          const busy = item.active > 0 || item.waiting > 0 || item.state === "starting";
          const meta = [
            item.gpu_names?.join(" + "),
            item.context ? fmtCtx(item.context) : "",
            item.slots ? `${item.slots}×` : "",
            item.backend ? item.backend.toUpperCase() : "",
          ].filter(Boolean).join(" · ");
          const pillCls = item.state === "running" ? "good" : "warn";
          const pillTxt = item.state === "starting" ? "Loading…" : (item.active ? `Loaded · ${item.active} active` : "Loaded");
          return `<div class="residency-row">
            <div class="residency-row-main">
              <span class="dot ${item.state === "running" ? "running" : "starting"}"></span>
              <button type="button" class="residency-link" data-mem-inspect="${esc(item.id)}" title="Open live telemetry">${esc(item.short || item.id)}</button>
              <span class="residency-meta">${esc(meta)}</span>
            </div>
            <span class="pill ${pillCls}">${esc(pillTxt)}</span>
            <button type="button" class="btn sm" data-mem-action="unload" data-mem-id="${esc(item.id)}" ${busy ? "disabled" : ""}>Park</button>
            ${item.warning ? `<div class="residency-warn">${esc(item.warning)}</div>` : ""}
          </div>`;
        }),
        ...parked.map((item) => {
          const parking = item.state === "parking";
          const meta = item.locked_bytes ? `${fmtGiB(item.locked_bytes)} in RAM` : "Parking to RAM…";
          return `<div class="residency-row">
            <div class="residency-row-main">
              <span class="dot sleeping"></span>
              <button type="button" class="residency-link" data-mem-open="${esc(item.model || item.id)}" title="Inspect in Models">${esc(item.short || item.id)}</button>
              <span class="residency-meta">${esc(meta)}</span>
            </div>
            <span class="pill accent">${parking ? "Parking…" : "In RAM"}</span>
            <button type="button" class="btn sm" data-mem-action="load" data-mem-id="${esc(item.id)}" ${parking ? "disabled" : ""}>Load</button>
            <button type="button" class="btn sm ghost" data-mem-action="release" data-mem-id="${esc(item.id)}" ${parking ? "disabled" : ""}>Free RAM</button>
            ${item.warning ? `<div class="residency-warn">${esc(item.warning)}</div>` : ""}
          </div>`;
        }),
      ].join("");
      const el = $("memoryRows");
      if (el.dataset.render !== rows) {
        el.innerHTML = rows;
        el.dataset.render = rows;
      }
    }

    function renderHome(d) {
      refreshPreset(d);
      renderPreset(d);
      renderMemoryStrip(d);
      const m = d.metrics || {}, srv = d.server;
      const running = srv.state === "running";
      const live = running && freshEngine(m);
      const latest = m.history?.at(-1);
      const activeGpu = d.telemetry_gpu || d.gpu;
      const gpu = running && latest && m.sampled_at - latest.t < TELEMETRY_GAP_SECONDS ? latest : activeGpu;
      const used = gpu?.mem_used;
      const res = d.residency || {};
      const loadedCount = (res.loaded || []).filter((x) => x.state === "running").length;
      if (running) {
        $("sessionName").textContent = loadedCount > 1 ? `${sessionModel(d)} (+${loadedCount - 1} more)` : sessionModel(d);
        $("sessionDot").className = "dot running";
        $("sessionPhase").textContent = live ? `${m.live.activity} · ${m.live.running || 0} running · ${m.live.waiting || 0} queued` : "Waiting for engine data";
      } else if (srv.state === "starting") {
        $("sessionName").textContent = `Loading ${sessionModel(d)}…`;
        $("sessionDot").className = "dot starting";
        $("sessionPhase").textContent = "";
      } else if (res.enabled) {
        $("sessionName").textContent = "Standby · Loads on demand";
        $("sessionDot").className = "dot sleeping";
        $("sessionPhase").textContent = res.available_count ? `${res.available_count} models available via /v1/models` : "Ready for API requests";
      } else {
        $("sessionName").textContent = "Server " + srv.state;
        $("sessionDot").className = "dot " + srv.state;
        $("sessionPhase").textContent = "";
      }
      $("homeApi").textContent = d.api_url;
      const stats = [
        ["Decode", live ? m.live.gen_tps : null, "tok/s", "gen", "data"],
        ["GPU load", gpu?.util, "%", "util", "good"],
        ["VRAM used", used != null ? used / 1024 : null, "GiB", "mem_pct", "sub"],
        ["Power", gpu?.power, "W", "power", "warn"],
      ];
      const pts = (m.history || []).filter(p => m.sampled_at - p.t <= 60);
      $("overviewMetrics").innerHTML = stats.map(([label, value, unit, key, color]) => {
        const max = ["util", "mem_pct"].includes(key) ? 100 : Math.max(1, ...pts.map(p => p[key] || 0));
        const path = seriesPath(pts, p => key === "gen" && p.hardware_only ? null : p[key],
          t => 300 - (m.sampled_at - t) * 5, y => 48 - y / max * 44);
        return `<div class="summary-metric" style="--ink:var(--${color})">
          <div>${label}</div><strong>${value == null ? "—" : value.toFixed(key === "gen" || key === "mem_pct" ? 1 : 0)}</strong> ${unit}
          <svg viewBox="0 0 300 52" preserveAspectRatio="none" aria-hidden="true">
            <path d="${path}" stroke="currentColor" fill="none" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>
          </svg></div>`;
      }).join("");
    }

    // Headless/background idle polling runs on a 4s cadence; allow margin for jitter / slow polls.
    const TELEMETRY_GAP_SECONDS = 10;

    function freshEngine(m) {
      const last = m.history?.at(-1);
      return Boolean(last && !last.hardware_only && m.sampled_at - last.t < TELEMETRY_GAP_SECONDS);
    }

    $("btnTheme").onclick = () => {
      const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      document.documentElement.dataset.theme = next === "light" ? "light" : "";
      localStorage.setItem("ai-station-theme", next);
    };

    // ---- Fetch state & catalog ----
    let catalogSeq = 0, catalogInFlight = null, catalogAbort = null;
    function refreshCatalog(force = false) {
      if (catalogInFlight && !force) return catalogInFlight;
      if (catalogAbort) catalogAbort.abort();
      const seq = ++catalogSeq;
      const controller = new AbortController();
      catalogAbort = controller;
      const req = (async () => {
        try {
          const res = await api("/api/catalog" + (force ? "?refresh=1" : ""), { signal: controller.signal });
          if (seq !== catalogSeq) return;
          state.catalog = res.items || [];
          state.lastCatalogFetch = Date.now();
          if (!state.selectedModel && state.data) {
            state.selectedModel = state.data.active_model_id || (res.recommendation && res.recommendation.model_id) || "";
          }
          renderStudio();
          renderFamilyStrip();
          if (state.data) {
            renderHero(state.data);
            renderQwen4Profiles(state.data);
          }
        } catch (e) {
          if (seq !== catalogSeq || e?.name === "AbortError") return;
          console.error(e);
        } finally {
          if (catalogInFlight === req) catalogInFlight = null;
          if (catalogAbort === controller) catalogAbort = null;
        }
      })();
      catalogInFlight = req;
      return req;
    }

    let pendingPoll = null;
    async function pollState() {
      pendingPoll?.abort();
      const controller = new AbortController();
      pendingPoll = controller;
      const timer = setTimeout(() => controller.abort(), 8000);
      try {
        const stateUrl = state.inspectModel ? "/api/state?inspect=" + encodeURIComponent(state.inspectModel) : "/api/state";
        const d = await api(stateUrl, {signal: controller.signal, cache: "no-store"});
        if (pendingPoll !== controller) return;
        const hadDisconnect = state.pollFailures >= 2;
        state.pollFailures = 0;
        if (!state.loadedVersion && d.version) {
          state.loadedVersion = d.version;
        } else if (state.loadedVersion && d.version && d.version !== state.loadedVersion) {
          state.suppressBye = true;
          state.updateRestarting = false;
          window.location.reload();
          return;
        }
        const upd = d.update || {};
        if (upd.status === "restarting") {
          state.updateRestarting = true;
          state.updateRestartTarget = (upd.available && upd.available.version) || state.updateRestartTarget;
          if (!state.updateRestartSince) state.updateRestartSince = Date.now();
        } else if (state.updateRestarting && (hadDisconnect || upd.status === "error")) {
          state.updateRestarting = false;
          state.updateRestartSince = 0;
        }
        if (state.manualUpdateCheck && upd.status && upd.status !== "checking") {
          state.manualUpdateCheck = false;
          if (upd.status === "available" && upd.available) {
            toast(`Update v${upd.available.version} available`, "good");
          } else if (upd.status === "up_to_date") {
            toast(`AI Station is up to date (v${d.version})`, "good");
          } else if (upd.status === "error") {
            toast(upd.error || "Update check failed", "bad");
          }
        }
        const prevSetup = state.data && state.data.setup ? state.data.setup.state : "";
        const prevSrvState = state.data && state.data.server ? state.data.server.state : "";
        const enginesChanged = !d.engine_updates?.busy && (
          state.data?.engine_updates?.busy ||
          state.data?.engine_updates?.engines.map(e => e.current).join() !== d.engine_updates?.engines.map(e => e.current).join()
        );
        const prevActive = state.data ? state.data.active_model_id : "";
        const loadedIds = (d.residency?.loaded || []).map((x) => `${x.id}:${x.model}:${x.state}`).join(",");
        const parkedIds = (d.residency?.parked || []).map((x) => `${x.id}:${x.model}:${x.state}`).join(",");
        const nextResSig = `${d.server?.model_id}|${loadedIds}|${parkedIds}`;
        const residencyChanged = nextResSig !== state.residencySig;
        state.residencySig = nextResSig;
        if (state.inspectModel && !(d.residency?.loaded || []).some((x) => x.id === state.inspectModel)) {
          state.inspectModel = "";
        }
        state.data = d;
        const parkButton = $("btnParkSelected");
        if (parkButton) parkButton.disabled = Boolean(modelResidency(d, state.selectedModel).loadedEntry?.active);
        syncLoadSelectedButton();
        if (state.frozen && (state.frozen.server.state !== d.server.state ||
            state.frozen.server.model_id !== d.server.model_id ||
            (d.server.uptime || 0) < (state.frozen.server.uptime || 0))) {
          $("freeze").click();
        }
        if (!state.selectedModel) state.selectedModel = d.active_model_id;
        renderTopbar(d);
        renderHero(d);
        renderQwen4Profiles(d);
        renderSetupBanner(d);
        renderUpdateBanner(d);
        renderEngineUpdates(d.engine_updates);
        renderGithubAccount(d);
        renderMigrationBanner(d);
        if (state.view === "home") renderHome(d);
        else if (state.view === "telemetry" && !state.frozen) updateMonitor();
        if (d.setup?.conversion && d.setup.state !== "running" &&
            (prevSetup === "running" || state.converting === d.setup.model_id)) {
          state.converting = "";
          if (d.setup.state === "done") {
            toast("Ready in your library", "good");
            await showConversion(d.setup.model_id);
          } else {
            toast(d.setup.error || "Conversion stopped", "bad");
          }
        } else if (enginesChanged || (prevSetup === "running" && d.setup.state !== "running")) {
          refreshCatalog(true);
        } else if (!state.catalog.length) {
          refreshCatalog(false);
        } else {
          renderFamilyStrip();
          if (residencyChanged || prevSrvState !== (d.server && d.server.state) || prevActive !== d.active_model_id) {
            renderStudio();
          }
        }
      } catch (e) {
        if (pendingPoll !== controller) return;
        state.pollFailures += 1;
        if (state.updateRestarting) {
          const elapsedSec = Math.max(0, Math.round((Date.now() - (state.updateRestartSince || Date.now())) / 1000));
          if (elapsedSec < 120) {
            const box = $("updateBanner");
            box.classList.add("show");
            const verTxt = state.updateRestartTarget ? `v${state.updateRestartTarget}` : "new version";
            $("updateTitle").textContent = `Restarting AI Station into ${verTxt}…`;
            $("updateVer").className = "pill accent";
            $("updateVer").textContent = "restarting";
            $("updateDetail").textContent = `Waiting for updated backend to come online (${elapsedSec}s)…`;
            $("updateProgressTrack").classList.remove("hidden");
            $("updateBar").style.width = "100%";
            $("btnInstallUpdate").disabled = true;
            $("btnCancelUpdate").classList.add("hidden");
            $("btnDismissUpdate").classList.add("hidden");
            const sTrack = $("settingsUpdateProgressTrack");
            if (sTrack) sTrack.classList.remove("hidden");
            const sBar = $("settingsUpdateBar");
            if (sBar) sBar.style.width = "100%";
            const sInst = $("btnSettingsInstallUpdate");
            if (sInst) { sInst.disabled = true; sInst.textContent = "Restarting…"; }
            const sCancel = $("btnSettingsCancelUpdate");
            if (sCancel) sCancel.classList.add("hidden");
            const sNote = $("updateCheckNote");
            if (sNote) {
              sNote.style.color = "var(--data)";
              sNote.textContent = `Restarting into ${verTxt} — waiting for updated backend (${elapsedSec}s)…`;
            }
            $("errorBanner").classList.add("hidden");
            $("statusDot").className = "dot starting";
            $("statusState").textContent = "updating";
            return;
          }
          state.updateRestarting = false;
          state.updateRestartSince = 0;
          const sNote = $("updateCheckNote");
          if (sNote) {
            sNote.style.color = "var(--bad)";
            sNote.textContent = "Update restart timed out. Reopen AI Station or inspect update-handoff.log.";
          }
          const sTrack = $("settingsUpdateProgressTrack");
          if (sTrack) sTrack.classList.add("hidden");
          const err = $("errorBanner");
          err.classList.remove("hidden");
          err.innerHTML = `<strong>Update restart timed out.</strong> Reopen AI Station or inspect <code>update-handoff.log</code>.`;
          $("statusDot").className = "dot error";
          $("statusState").textContent = "offline";
          return;
        }
        if (state.pollFailures >= 2) {
          $("dataAge").textContent = "Offline · last snapshot";
          $("sessionPhase").textContent = "Offline · last snapshot";
          $("runPreset").disabled = true;
          $("tabLiveDot").classList.remove("on");
          const err = $("errorBanner");
          err.classList.remove("hidden");
          err.innerHTML = `<strong>Disconnected from AI Station backend.</strong> Restart AI Station or wait while reconnecting…`;
          $("statusDot").className = "dot error";
          $("statusState").textContent = "offline";
        }
      } finally {
        clearTimeout(timer);
        if (pendingPoll === controller) pendingPoll = null;
      }
    }

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) pollState();
    });
    window.addEventListener("pageshow", event => {
      if (event.persisted) pollState();
    });
    window.addEventListener("pagehide", event => {
      if (event.persisted || state.suppressBye) return;
      try { navigator.sendBeacon("/api/bye", "{}"); } catch (_) {}
    });

    function renderTopbar(d) {
      $("verTag").textContent = "v" + d.version;
      $("mockTag").classList.toggle("hidden", !d.mock);
      const res = d.residency || {};
      const loaded = res.loaded || [];
      const st = d.server.state || "stopped";
      const topLive = freshEngine(d.metrics || {}) ? d.metrics.live : {};
      const running = st === "running" || st === "starting" || st === "sleeping" || loaded.length > 0;
      const dotState = st === "running" || st === "starting" || st === "error" || st === "sleeping"
        ? st : (res.enabled ? "sleeping" : st);
      $("statusDot").className = "dot " + dotState;
      let topStateTxt = st;
      if (st === "running" && topLive.activity === "prefill") {
        topStateTxt = topLive.prefill_progress != null
          ? `prefill ${Math.round(Math.max(0, Math.min(1, topLive.prefill_progress)) * 100)}%`
          : "prefill";
      } else if (loaded.length > 1) {
        topStateTxt = `${loaded.length} loaded`;
      } else if (!running && res.enabled) {
        topStateTxt = "standby";
      }
      $("statusState").textContent = topStateTxt;
      $("statusModel").textContent = sessionModel(d);

      $("btnStart").classList.toggle("hidden", running);
      $("btnStop").classList.toggle("hidden", !running);
      $("btnStop").textContent = res.enabled ? "Park" : "Stop";
      $("btnStop").title = res.enabled ? "Park loaded model(s) in RAM to free GPU VRAM" : "Stop inference server";
      $("tabLiveDot").classList.toggle("on", running);

      // Automatic selection remains available on multi-GPU systems.
      const sel = $("gpuSelect");
      const gpus = d.all_gpus || [];
      sel.classList.toggle("hidden", gpus.length <= 1);
      const key = `${d.gpu_selection?.auto ? "1" : "0"}|` + gpus.map((g) => `${g.index}:${g.name}:${g.short_name || ""}:${g.selected}`).join("|");
      if (sel.dataset.key !== key) {
        sel.dataset.key = key;
        const nameCounts = new Map();
        for (const g of gpus) {
          const label = g.short_name || g.name || "";
          nameCounts.set(label, (nameCounts.get(label) || 0) + 1);
        }
        const opts = ['<option value="">GPU: Auto (Best)</option>'];
        for (const g of gpus) {
          const gib = g.mem_total ? Math.round(g.mem_total / 1024) + "G" : "?";
          const mark = g.selected ? "● " : "";
          const label = g.short_name || g.name || "";
          const dup = (nameCounts.get(label) || 0) > 1;
          const idxStr = String(g.index);
          opts.push(`<option value="${esc(idxStr)}" ${g.selected && !d.gpu_selection?.auto ? "selected" : ""}>${mark}${dup ? `GPU ${esc(idxStr)}: ` : ""}${esc(label)} (${gib})</option>`);
        }
        sel.innerHTML = opts.join("");
        const chosen = !d.gpu_selection?.auto ? gpus.find((g) => g.selected) : null;
        sel.value = chosen != null ? String(chosen.index) : "";
      }

      const err = $("errorBanner");
      const setupErr = d.setup && d.setup.state === "failed" && d.setup.error ? d.setup : null;
      if (d.server.error) {
        err.classList.remove("hidden");
        err.innerHTML = `<strong>Engine Error:</strong> ${esc(d.server.error)}` + (d.server.hint ? `<div style="margin-top:4px;color:var(--warn)">${esc(d.server.hint)}</div>` : "");
      } else if (d.server.park_note) {
        err.classList.remove("hidden");
        err.innerHTML = `<strong>Model Unloaded:</strong> ${esc(d.server.park_note)}`;
      } else if (d.server.notice) {
        err.classList.remove("hidden");
        err.innerHTML = `<strong>Engine Update Not Used:</strong> ${esc(d.server.notice)}<div style="margin-top:4px;color:var(--warn)">Settings &gt; App &amp; Advanced &gt; Engine Updates shows which models stay on an older version.</div>`;
      } else if (setupErr) {
        err.classList.remove("hidden");
        const detail = setupErr.detail ? ` (${esc(setupErr.detail)})` : "";
        const lastLog = (setupErr.log && setupErr.log.length) ? `<div style="margin-top:4px;color:var(--warn)">${esc(setupErr.log[setupErr.log.length - 1])}</div>` : "";
        err.innerHTML = `<strong>Setup Error:</strong> ${esc(setupErr.error)}${detail}${lastLog}`;
      } else if (res.error) {
        err.classList.remove("hidden");
        err.innerHTML = `<strong>API Listener Warning:</strong> ${esc(res.error)}`;
      } else {
        err.classList.add("hidden");
      }
    }

    function renderSetupBanner(d) {
      const s = d.setup || {};
      const box = $("setupBanner");
      const upgrade = s.state === "needed" && s.upgrade && s.model_id === d.active_model_id;
      $("upgradeBanner").classList.toggle("show", Boolean(upgrade));
      if (upgrade) {
        $("upgradeTitle").textContent = `${d.active_model?.short || s.model_id} needs a one-time setup`;
        $("upgradeDetail").textContent = `This version needs ${s.upgrade}. Until then, API requests for this model fail.`;
      }
      if (s.state === "running") {
        box.classList.add("show");
        $("setupTitle").textContent = `${s.conversion ? "Preparing" : "Provisioning"} ${s.model_id}…`;
        $("setupStep").textContent = s.step || "downloading";
        $("setupPct").textContent = `${(s.progress || 0).toFixed(1)}%`;
        $("setupDetail").textContent = s.detail || "";
        $("setupBar").style.width = `${Math.min(100, Math.max(2, s.progress || 0))}%`;
      } else {
        box.classList.remove("show");
      }
    }

    $("btnUpgradeModel").onclick = async (event) => {
      const button = event.currentTarget;
      const id = state.data.setup.model_id;
      await switchAndLoadModel({id, short: state.data.active_model?.short || id}, button);
      button.disabled = false;
    };

    let lastEngineRows = "";
    async function engineAction(action, engine, enabled, confirmed) {
      try {
        await api("/api/engines/update", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action, engine, enabled, confirmed }),
        });
      } catch (e) { toast(e.message, "bad"); }
      lastEngineRows = "";
      pollState();
    }
    $("engineCheck").onclick = () => engineAction($("engineCheck").dataset.action);
    $("engineRows").onclick = (event) => {
      const button = event.target.closest("button[data-action]");
      if (button) engineAction(button.dataset.action, button.dataset.engine);
    };
    $("engineRows").onchange = (event) => {
      const input = event.target;
      if (input.dataset.engine) engineAction("auto", input.dataset.engine, input.checked);
    };

    const gigabytes = (bytes) => (bytes / 1e9).toFixed(1) + " GB";
    let cleanupAsked = false;
    let cleanupListed = {};
    function openCleanup() {
      const dialog = $("cleanupDialog");
      if (dialog.open) return;
      const rows = state.data.engine_updates.cleanup.engines;
      cleanupListed = Object.fromEntries(rows.map(e => [e.id, e.names]));
      $("cleanupRows").innerHTML = rows.map(e => {
        const leftovers = e.names.length - e.versions;
        const parts = [
          e.versions ? `${e.versions} old version${e.versions > 1 ? "s" : ""}` : "",
          leftovers ? `${leftovers} unfinished download${leftovers > 1 ? "s" : ""}` : "",
        ].filter(Boolean).join(", ");
        return `<li><strong>${esc(e.label)}</strong> · ${esc(parts)} · ${gigabytes(e.bytes)}</li>`;
      }).join("");
      $("cleanupDelete").textContent = `Delete ${gigabytes(state.data.engine_updates.cleanup.bytes)}`;
      dialog.showModal();
    }
    $("engineCleanupOpen").onclick = openCleanup;
    $("cleanupDelete").onclick = () => { $("cleanupDialog").close(); engineAction("clean", "", undefined, cleanupListed); };
    $("cleanupKeep").onclick = () => { $("cleanupDialog").close(); engineAction("keep", "", undefined, cleanupListed); };

    function renderEngineCleanup(u) {
      const old = u.cleanup;
      const found = Boolean(old && old.engines.length);
      $("engineCleanup").classList.toggle("hidden", !found);
      if (!found) return;
      $("engineCleanupText").textContent = `Old versions and unfinished downloads use ${gigabytes(old.bytes)}.`;
      $("engineCleanupOpen").disabled = u.busy;
      // Ask once per visit, and never on top of another dialog.
      if (old.ask && !u.busy && !cleanupAsked && !document.querySelector("dialog[open]")) {
        cleanupAsked = true;
        openCleanup();
      }
    }

    function renderEngineUpdates(u) {
      if (!u) return;
      $("engineMessage").textContent = u.message || "Check for available releases to manage engines.";
      $("engineCheck").textContent = u.busy ? "Cancel" : "Check Engines";
      $("engineCheck").dataset.action = u.busy ? "cancel" : "check";
      renderEngineCleanup(u);
      const signature = JSON.stringify([u.busy, u.engines]);
      if (signature === lastEngineRows) return;
      lastEngineRows = signature;
      const disabled = u.busy ? "disabled" : "";
      $("engineRows").innerHTML = u.engines.map(e => {
        const version = e.current || (e.current === "" ? "Not managed" : "Checking…");
        const latest = e.latest && e.latest !== e.current ? " · Latest " + e.latest : "";
        const id = esc(e.id);
        return `<div class="switch-row" style="flex-wrap:wrap;gap:8px">
          <span class="switch-copy" style="flex:1 1 190px;overflow-wrap:anywhere">
            <strong>${esc(e.label)}</strong><span>${esc(version + latest)}</span>
            ${e.error ? `<span>${esc(e.error)}</span>` : ""}
            ${(e.held || []).map(h => `<span>${esc(h.family)} stays on ${esc(h.version || "the built-in version")} because ${esc(version)} did not start</span>`).join("")}
          </span>
          ${(e.held || []).length ? `<button type="button" class="btn sm" data-action="retry" data-engine="${id}" ${disabled}>Try Again</button>` : ""}
          ${e.rollback ? `<button type="button" class="btn sm" data-action="rollback" data-engine="${id}" ${disabled}>Roll Back</button>` : ""}
          ${e.available ? `<button type="button" class="btn sm primary" data-action="install" data-engine="${id}" ${disabled}>${e.current ? "Update" : "Install"} · ${Math.ceil(e.size / 1e6)} MB</button>` : ""}
          <label style="display:flex;align-items:center;gap:6px;font-size:12px">Auto
            <input type="checkbox" class="switch" role="switch" data-engine="${id}" aria-label="Auto-update ${esc(e.label)}" ${e.auto ? "checked" : ""} ${disabled}>
          </label>
        </div>`;
      }).join("");
    }

    function renderGithubAccount(d) {
      const g = d.github;
      $("githubAccount").classList.toggle("hidden", !g);
      if (!g) return;
      $("githubConnected").classList.toggle("hidden", !g.connected);
      $("githubConnect").classList.toggle("hidden", g.connected && !g.rejected);
      $("githubHelp").classList.toggle("hidden", g.connected && !g.rejected);
      $("btnGithubCli").classList.toggle("hidden", !g.gh_available);
      const status = $("githubStatus");
      status.style.color = g.rejected ? "var(--bad)" : "var(--good)";
      status.textContent = g.rejected
        ? `GitHub no longer accepts the token for ${g.login}. Connect again.`
        : `Connected as ${g.login}`
          + (g.rate_limit ? ` · ${g.rate_limit.toLocaleString("en-US")} requests per hour` : "")
          + (g.saved ? "" : " · kept until you quit");
    }

    let requestingCheck = false;
    function renderUpdateBanner(d) {
      const u = d.update || {};
      const rel = u.available;
      const box = $("updateBanner");
      const checkBtn = $("btnCheckUpdates");
      const checkNote = $("updateCheckNote");
      const sInstallBtn = $("btnSettingsInstallUpdate");
      const sCancelBtn = $("btnSettingsCancelUpdate");
      const sLink = $("settingsUpdateLink");
      const sTrack = $("settingsUpdateProgressTrack");
      const sBar = $("settingsUpdateBar");
      const st = u.status || (rel ? "available" : "idle");
      const busy = ["downloading", "verifying", "restarting"].includes(st);
      const checking = requestingCheck || state.manualUpdateCheck || st === "checking";
      const prog = Array.isArray(u.progress) && u.progress.length === 2 ? u.progress : null;
      const doneBytes = prog ? Number(prog[0] || 0) : 0;
      const totalBytes = prog ? Number(prog[1] || 0) : 0;
      const pct = totalBytes > 0 ? Math.min(100, Math.round((doneBytes * 100) / totalBytes)) : 0;

      let detail = u.error || (rel && rel.summary) || "";
      if (st === "downloading") {
        const doneMb = (doneBytes / 1048576).toFixed(1);
        detail = totalBytes > 0
          ? `${doneMb} / ${(totalBytes / 1048576).toFixed(1)} MB (${pct}%) — downloading verified installer…`
          : `${doneMb} MB downloaded…`;
      } else if (st === "verifying") {
        detail = "Verifying checksum and origin…";
      } else if (st === "restarting") {
        detail = `Applying v${rel ? rel.version : ""} and restarting AI Station…`;
      }

      if (checkBtn) {
        checkBtn.disabled = checking || busy;
        checkBtn.textContent = checking ? "Checking…" : "Check for Updates Now";
      }
      if (sInstallBtn) {
        const showInstall = Boolean(rel && u.can_self_update);
        sInstallBtn.classList.toggle("hidden", !showInstall);
        sInstallBtn.disabled = checking || busy;
        if (st === "downloading") sInstallBtn.textContent = "Downloading…";
        else if (st === "verifying") sInstallBtn.textContent = "Verifying…";
        else if (st === "restarting") sInstallBtn.textContent = "Restarting…";
        else if (st === "error") sInstallBtn.textContent = "Retry Install";
        else sInstallBtn.textContent = rel ? `Install v${rel.version} & Restart` : "Install & Restart";
      }
      if (sCancelBtn) {
        sCancelBtn.classList.toggle("hidden", !(rel && ["downloading", "verifying"].includes(st)));
      }
      if (sLink) {
        sLink.classList.toggle("hidden", !rel);
        if (rel) {
          sLink.href = rel.url || "https://github.com/mfgAkilae/AIStation/releases";
          sLink.textContent = u.can_self_update ? "Release Notes" : `Download v${rel.version}`;
        }
      }
      if (sTrack && sBar) {
        sTrack.classList.toggle("hidden", !(rel && busy));
        if (rel && busy) {
          sBar.style.width = st === "downloading" ? `${Math.max(3, pct)}%` : "100%";
        }
      }
      if (checkNote) {
        const checkedStr = u.checked_at ? new Date(u.checked_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";
        if (checking) {
          checkNote.style.color = "var(--muted)";
          checkNote.textContent = "Checking GitHub Releases…";
        } else if (rel && busy) {
          checkNote.style.color = "var(--data)";
          checkNote.textContent = detail;
        } else if (u.status === "error" && u.error) {
          checkNote.style.color = "var(--bad)";
          checkNote.textContent = u.error;
        } else if (rel) {
          checkNote.style.color = "var(--good)";
          checkNote.textContent = `v${rel.version} available` + (checkedStr ? ` · checked ${checkedStr}` : "");
        } else if (u.status === "up_to_date") {
          checkNote.style.color = "var(--muted)";
          checkNote.textContent = `Up to date (v${d.version})` + (checkedStr ? ` · checked ${checkedStr}` : "");
        } else {
          checkNote.style.color = "var(--muted)";
          checkNote.textContent = checkedStr ? `Last checked ${checkedStr}` : "";
        }
      }

      if (!rel || u.dismissed) {
        box.classList.remove("show");
        return;
      }
      box.classList.add("show");

      $("updateTitle").textContent = st === "restarting"
        ? `Restarting into AI Station v${rel.version}…`
        : `AI Station v${rel.version} available`;

      const pill = $("updateVer");
      if (st === "error") {
        pill.className = "pill bad";
        pill.textContent = "failed";
      } else if (st === "downloading") {
        pill.className = "pill accent";
        pill.textContent = totalBytes > 0 ? `downloading ${pct}%` : "downloading";
      } else if (st === "verifying") {
        pill.className = "pill accent";
        pill.textContent = "verifying";
      } else if (st === "restarting") {
        pill.className = "pill accent";
        pill.textContent = "restarting";
      } else {
        pill.className = "pill good";
        pill.textContent = `v${rel.version}`;
      }

      $("updateDetail").textContent = detail;
      $("updateLink").href = rel.url || "https://github.com/mfgAkilae/AIStation/releases";

      const track = $("updateProgressTrack");
      const bar = $("updateBar");
      track.classList.toggle("hidden", !busy);
      if (busy) {
        bar.style.width = st === "downloading" ? `${Math.max(3, pct)}%` : "100%";
      }

      const btn = $("btnInstallUpdate");
      btn.classList.toggle("hidden", !u.can_self_update);
      btn.disabled = checking || busy;
      if (st === "downloading") btn.textContent = "Downloading…";
      else if (st === "verifying") btn.textContent = "Verifying…";
      else if (st === "restarting") btn.textContent = "Restarting…";
      else if (st === "error") btn.textContent = "Retry Install";
      else btn.textContent = "Install & Restart";

      $("btnCancelUpdate").classList.toggle("hidden", !["downloading", "verifying"].includes(st));
      $("btnDismissUpdate").classList.toggle("hidden", busy);
    }

    async function installAppUpdate() {
      try {
        const res = await api("/api/update/install", { method: "POST" });
        if (res && res.version) state.updateRestartTarget = res.version;
        toast("Downloading verified update…");
        pollState();
      } catch (e) {
        const checkNote = $("updateCheckNote");
        if (checkNote) {
          checkNote.style.color = "var(--bad)";
          checkNote.textContent = "Update failed: " + e.message;
        }
        toast("Update failed: " + e.message, "bad");
      }
    }
    async function cancelAppUpdate() {
      try {
        await api("/api/update/cancel", { method: "POST" });
        toast("Cancelling update download…");
        pollState();
      } catch (e) {
        const checkNote = $("updateCheckNote");
        if (checkNote) {
          checkNote.style.color = "var(--bad)";
          checkNote.textContent = "Cancel failed: " + e.message;
        }
        toast("Cancel failed: " + e.message, "bad");
      }
    }
    $("btnInstallUpdate").onclick = installAppUpdate;
    $("btnSettingsInstallUpdate").onclick = installAppUpdate;
    $("btnCancelUpdate").onclick = cancelAppUpdate;
    $("btnSettingsCancelUpdate").onclick = cancelAppUpdate;
    $("btnDismissUpdate").onclick = async () => {
      await api("/api/update/dismiss", { method: "POST" });
      pollState();
    };

    function renderMigrationBanner(d) {
      const m = d && d.migration;
      const box = $("migrationBanner");
      if (!box) return;
      if (!m || m.dismissed) {
        box.classList.remove("show");
        return;
      }
      box.classList.add("show");
      const labels = (m.source_labels || m.sources || []).join(" & ") || "legacy Station";
      $("migrationTitle").textContent = `Migrated from ${labels}`;
      const bits = [];
      if (m.active_model) bits.push(`Active model: ${m.active_model}`);
      if (m.migrated_agents && m.migrated_agents.length) bits.push(`Agents synced: ${m.migrated_agents.join(", ")}`);
      bits.push("Existing weights and runtimes are reused in place.");
      $("migrationDetail").textContent = bits.join(" · ");
    }

    $("btnDismissMigration").onclick = async () => {
      try { await api("/api/migration/dismiss", { method: "POST" }); } catch (_) {}
      $("migrationBanner").classList.remove("show");
      pollState();
    };

    // The selected model can be parked while the server snapshot follows a different worker.
    function modelResidency(d, mid) {
      const matches = (entry) => (entry.model || entry.id) === mid;
      const loaded = (d?.residency?.loaded || []).filter(matches);
      const loadedEntry = loaded.find((x) => x.state === "running") || loaded[0];
      const parkedEntry = d?.residency?.parked?.find(matches);
      const running = loadedEntry ? loadedEntry.state === "running"
        : !parkedEntry && d?.server?.model_id === mid && d?.server?.state === "running";
      return {loadedEntry, parkedEntry, running};
    }

    function inspectRunningModel(mid) {
      state.inspectModel = modelResidency(state.data, mid).loadedEntry?.id || mid;
      setView("telemetry");
      pollState();
    }

    function renderHero(d) {
      const rec = d.recommendation || {};
      const tierTxt = [(rec.tier || "").toUpperCase(), rec.blackwell ? "Blackwell" : ""].filter(Boolean).join(" · ");
      $("heroTier").textContent = tierTxt || "AUTO";
      $("heroTitle").textContent = rec.model_title || rec.model_id || "Detecting…";
      $("heroReason").textContent = rec.reason || "";

      const hwParts = [];
      if (d.gpu) {
        const tot = ((d.gpu.mem_total || 0) / 1024).toFixed(1);
        const free = ((d.gpu.mem_free || 0) / 1024).toFixed(1);
        hwParts.push(`<strong>${esc(d.gpu.short_name)}</strong> (${free}/${tot} GiB free)`);
      }
      if (d.host && d.host.ram_total_gib) {
        hwParts.push(`${d.host.ram_avail_gib}/${d.host.ram_total_gib} GiB RAM · ${d.host.cpu_cores} threads`);
      }
      hwParts.push((d.gpu_selection?.backend || "auto").toUpperCase());
      $("heroHwText").innerHTML = hwParts.join(" · ");

      const recItem = state.catalog.find((x) => x.id === rec.model_id);
      const readyPill = $("heroReadyPill");
      const btnLoad = $("btnLoadIdeal");
      if (recItem) {
        readyPill.classList.remove("hidden");
        const runningIdeal = modelResidency(d, rec.model_id).running;
        if (runningIdeal || recItem.ready) {
          const src = recItem.reused_from && recItem.reused_from.length ? ` · reused from ${recItem.reused_from.join(", ")}` : "";
          readyPill.className = "pill good";
          readyPill.textContent = `Ready${src}`;
          btnLoad.textContent = runningIdeal ? "View telemetry" : `Load ${rec.model_short}`;
          btnLoad.className = runningIdeal ? "btn good" : "btn primary";
        } else {
          readyPill.className = "pill warn";
          readyPill.textContent = `${recItem.missing_gb} GB download`;
          btnLoad.textContent = `Download & Load ${rec.model_short}`;
          btnLoad.className = "btn primary";
        }
      } else {
        readyPill.classList.add("hidden");
      }
    }

    function renderQwen4Profiles(d) {
      const panel = $("qwen4ProfilesPanel");
      const grid = $("qwen4ProfilesGrid");
      if (!panel || !grid) return;
      const q4Profiles = (d && d.qwen4_profiles) || [];
      const m5Profiles = (d && d.mistral5_profiles) || [];
      const museProfiles = (d && d.muse_profiles) || [];
      const glmProfiles = (d && d.glm5_profiles) || [];
      const inkProfiles = (d && d.inkling_profiles) || [];
      const byTab = { qwen4: q4Profiles, mistral5: m5Profiles, muse: museProfiles, glm5: glmProfiles, inkling: inkProfiles };
      const available = ["qwen4", "mistral5", "muse", "glm5", "inkling"].filter((k) => byTab[k].length > 0);
      $("toggleProfiles").classList.toggle("hidden", !available.length);
      if (!available.length) {
        panel.classList.add("hidden");
        return;
      }
      if (!available.includes(state.profileTab)) state.profileTab = available[0];
      const profiles = byTab[state.profileTab];
      panel.classList.remove("hidden");
      const titleEl = $("qwen4ProfilesTitleText");
      const tabTitles = {
        qwen4: "Qwen4 Default Profiles",
        mistral5: "Mistral 5 Nano Profiles",
        muse: "Muse Glimmer 1.5 Profiles",
        glm5: "GLM-5 Default Profiles",
        inkling: "Inkling 2 Default Profiles",
      };
      if (titleEl) titleEl.textContent = tabTitles[state.profileTab] || "Default Profiles";
      const tabBox = $("profileFamilyTabs");
      if (tabBox) {
        tabBox.classList.toggle("hidden", available.length <= 1);
        tabBox.querySelectorAll("[data-profile-tab]").forEach((btn) => {
          const k = btn.dataset.profileTab;
          btn.classList.toggle("hidden", !available.includes(k));
          btn.classList.toggle("active", k === state.profileTab);
        });
      }
      const subParts = [];
      if (d.gpu) subParts.push(`${d.gpu.short_name} (${((d.gpu.mem_free || d.gpu.mem_total || 0) / 1024).toFixed(1)} GiB free)`);
      if (d.host && d.host.ram_total_gib) subParts.push(`${d.host.ram_total_gib} GiB RAM`);
      $("qwen4ProfilesSub").textContent = subParts.length ? `Tuned for ${subParts.join(" · ")}` : "Tuned for this PC";

      const runningProfiles = new Set(profiles.filter(p => p.active && modelResidency(d, p.model_id).running).map(p => p.id));
      const profileKey = JSON.stringify([[...runningProfiles], state.profileTab, profiles.map(p => [p.id, p.model_id, p.badge, p.summary, p.ok, p.active, p.ready, p.missing_gb, p.recommended])]);
      if (grid.dataset.key === profileKey) return;
      grid.dataset.key = profileKey;
      grid.innerHTML = profiles.map((p) => {
        const catItem = state.catalog.find((x) => x.id === p.model_id);
        const ready = p.ready != null ? p.ready : !!(catItem && catItem.ready);
        const missingGb = p.missing_gb != null ? p.missing_gb : (catItem ? catItem.missing_gb : 0);
        const isRunning = runningProfiles.has(p.id);
        const badgeCls = p.recommended ? "pill good" : ((p.id === "qwen4_deep" || p.id === "inkling_long" || (p.id === "glm5_peer" && String(p.badge || "").startsWith("Free"))) ? "pill warn" : "pill accent");
        let tagHtml = `<span class="q4-prof-tag">${ready ? "On disk" : (missingGb > 0 ? `${missingGb} GB` : "Setup")}</span>`;
        if (isRunning) tagHtml = `<span class="q4-prof-tag accent">Running</span>`;
        else if (p.active) tagHtml = `<span class="q4-prof-tag accent">Active</span>`;
        else if (p.recommended) tagHtml = `<span class="q4-prof-tag good">Default</span>`;

        const btnLabel = isRunning ? "Telemetry" : (ready ? "Load" : (missingGb > 0 ? `Get & Load` : "Apply"));
        const btnCls = isRunning ? "btn sm good" : (p.recommended || p.active ? "btn sm primary" : "btn sm");
        const cardCls = `q4-prof-card${p.active ? " is-active" : ""}${p.recommended ? " is-rec" : ""}${ready ? " is-ready" : ""}`;
        return `<div class="${cardCls}" data-q4-card="${esc(p.id)}" data-q4-mid="${esc(p.model_id)}" title="${esc(p.model_title)} — ${esc(p.detail)}">
          <div class="q4-prof-top">
            <span class="q4-prof-name"><span class="q4-prof-dot"></span>${esc(p.name)}</span>
            <span class="${badgeCls}" style="font-size:10px;padding:1px 6px">${esc(p.badge)}</span>
          </div>
          <div class="q4-prof-model">${esc(p.model_short)} <span class="q4-prof-eng">· ${esc(p.engine_short)}</span></div>
          <div class="q4-prof-plan">${esc(p.summary)}</div>
          <div class="q4-prof-desc">${esc(p.detail)}</div>
          <div class="q4-prof-foot">
            ${tagHtml}
            <button type="button" class="${btnCls}" data-q4-apply="${esc(p.id)}" ${!p.ok && !isRunning ? "disabled" : ""}>${esc(btnLabel)}</button>
          </div>
        </div>`;
      }).join("");

      grid.querySelectorAll("[data-q4-card]").forEach((cardEl) => {
        cardEl.onclick = (e) => {
          if (e.target.closest("[data-q4-apply]")) return;
          $("clearFilters").click();
          state.selectedModel = cardEl.dataset.q4Mid;
          renderStudio();
          renderFamilyStrip();
        };
      });
      grid.querySelectorAll("[data-q4-apply]").forEach((btn) => {
        btn.onclick = async (e) => {
          e.stopPropagation();
          const pid = btn.dataset.q4Apply;
          const prof = profiles.find((x) => x.id === pid);
          if (prof && runningProfiles.has(pid)) {
            inspectRunningModel(prof.model_id);
            return;
          }
          await applyQwen4Preset(pid, btn);
        };
      });
    }

    async function applyQwen4Preset(presetId, btn) {
      try {
        if (btn) btn.disabled = true;
        const res = await api("/api/preset", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ preset: presetId, load: true, auto_download: true }),
        });
        if (res && res.model_id) state.selectedModel = res.model_id;
        if (res.loaded === false) {
          toast(res.message || `Applied ${presetId}, but failed to start model`, "bad");
          pollState();
          refreshCatalog(true);
          return;
        }
        if (res && res.model_id) state.inspectModel = res.model_id;
        toast(res.message || `Applied ${presetId}`, "good");
        setView("telemetry");
        pollState();
        refreshCatalog(true);
      } catch (err) {
        toast("Profile apply failed: " + err.message, "bad");
      } finally {
        if (btn && btn.isConnected) btn.disabled = false;
      }
    }

    function renderFamilyStrip() {
      if (!state.data) return;
      const rec = state.data.recommendation || {};
      const picks = rec.family_picks || {};
      const fams = ["qwen4", "mistral5", "muse", "qwen38", "inkling", "gemma4"];
      const html = `<span class="fam-quick-lbl">Top picks:</span>` + fams.map((fid) => {
        const fmeta = state.data.families[fid] || { short: fid, engine_label: "" };
        const mid = picks[fid];
        const item = mid ? state.catalog.find((x) => x.id === mid) : null;
        if (!mid) {
          return `<button type="button" class="fam-quick-btn" disabled title="Needs larger GPU">
            <span>${esc(fmeta.short)}</span><span>—</span>
          </button>`;
        }
        const isAct = mid === state.selectedModel;
        const isReady = !!(item && item.ready);
        const title = item ? `${item.title} (${item.vram_gib} GiB · ${fmtCtx(item.context_fit_gpu)} ctx)` : mid;
        return `<button type="button" class="fam-quick-btn ${isAct ? "is-active" : ""} ${isReady ? "is-ready" : ""}" data-pick="${esc(mid)}" title="${esc(title)}">
          <span class="fq-dot"></span><span>${esc(fmeta.short)}:</span><b>${esc(item ? item.short : mid)}</b>
        </button>`;
      }).join("");
      if (state.picksHtml === html) return;
      state.picksHtml = html;
      $("familyStrip").innerHTML = html;
      $("familyStrip").querySelectorAll("[data-pick]").forEach((btn) => {
        btn.onclick = () => {
          $("clearFilters").click();
          state.selectedModel = btn.dataset.pick;
          const picked = state.catalog.find((x) => x.id === state.selectedModel);
          if (picked && ["qwen4", "mistral5", "muse", "glm5", "inkling"].includes(picked.family)) {
            state.profileTab = picked.family;
            if (state.data) renderQwen4Profiles(state.data);
          }
          renderStudio();
          renderFamilyStrip();
        };
      });
    }

    // ---- Model Studio ----
    function filteredCatalog() {
      const q = state.search.trim().toLowerCase();
      return state.catalog.filter((item) => {
        if (state.famFilter === "local" && !item.is_local) return false;
        else if (state.famFilter !== "all" && state.famFilter !== "local" && item.family !== state.famFilter) return false;

        if (state.onlyFits && !item.fits_gpu) return false;
        if (state.onlyReady && !item.installed) return false;

        if (state.catFilter === "standard" && !["standard", "official"].includes(item.category)) return false;
        else if (state.catFilter !== "all" && state.catFilter !== "standard" && item.category !== state.catFilter) return false;

        if (q) {
          const hay = `${item.id} ${item.title} ${item.family_label} ${item.category_label} ${item.quant_badge} ${item.tagline}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
    }

    function renderStudio() {
      const items = filteredCatalog();
      const total = state.catalog.length;
      $("clearFilters").classList.toggle("hidden", !(state.search || state.onlyFits || state.onlyReady || state.famFilter !== "all" || state.catFilter !== "all"));
      if (items.length && !items.some(x => x.id === state.selectedModel)) state.selectedModel = items[0].id;
      $("modelCountText").textContent = items.length === total
        ? `${total} models`
        : `${items.length} of ${total} models`;

      const list = $("modelList");
      if (!items.length) {
        list.innerHTML = `<div style="padding:24px 16px;color:var(--muted);font-size:13px">No models match the current filters.</div>`;
      } else {
        list.innerHTML = items.map((m) => {
          const sel = m.id === state.selectedModel ? "selected" : "";
          const {loadedEntry, parkedEntry, running} = modelResidency(state.data, m.id);
          const active = state.data && state.data.active_model_id === m.id;
          const loading = Boolean(loadedEntry && loadedEntry.state === "starting");
          let statusHtml = `<span class="m-status">${m.missing_gb > 0 ? `${m.missing_gb} GB` : "Setup"}</span>`;
          if (running) statusHtml = `<span class="m-status is-running"><span class="sdot"></span>Running</span>`;
          else if (loading) statusHtml = `<span class="m-status" style="color:var(--warn)"><span class="sdot"></span>Loading…</span>`;
          else if (parkedEntry) statusHtml = `<span class="m-status" style="color:var(--data)"><span class="sdot"></span>In RAM</span>`;
          else if (active) statusHtml = `<span class="m-status"><span class="sdot" style="background:var(--data)"></span>Selected</span>`;
          else if (!m.fits_gpu) statusHtml = `<span class="m-status is-large">Too large</span>`;
          else if (m.ready) statusHtml = `<span class="m-status is-ready"><span class="sdot"></span>Ready</span>`;
          else if (m.installed) statusHtml = `<span class="m-status"><span class="sdot" style="background:var(--data)"></span>On disk</span>`;

          const livePlan = (running && state.data?.server?.model_id === m.id) ? state.data.server.plan : null;
          const rowVram = (livePlan && livePlan.needed_gib != null)
            ? Number(livePlan.needed_gib).toFixed(1)
            : (loadedEntry && loadedEntry.planned_gib != null
                ? Number(loadedEntry.planned_gib).toFixed(1)
                : (m.fits_now && m.vram_gib_now != null ? m.vram_gib_now : m.vram_gib));
          const rowCtx = (livePlan && livePlan.context)
            ? livePlan.context
            : (loadedEntry && loadedEntry.context
                ? loadedEntry.context
                : (m.fits_now && m.context_fit_now > 0 ? m.context_fit_now : m.context_fit_gpu));
          const meta = [
            esc(m.family_label),
            esc(m.category_label),
            `<span class="mono">${rowVram} GiB</span>`,
            `<span class="mono">${fmtCtx(rowCtx)}</span>`,
          ];
          if (m.is_default) meta.push(`<span class="m-hl good">Recommended</span>`);
          else if (m.is_family_pick) meta.push(`<span class="m-hl">Top pick</span>`);
          if (m.reused_from && m.reused_from.length) meta.push(`<span>Reused</span>`);

          return `<button type="button" class="m-row ${sel} ${!m.fits_gpu ? "too-large" : ""}" data-mid="${esc(m.id)}">
            <div class="m-row-top">
              <span class="m-title">${esc(m.title)}</span>
              ${statusHtml}
            </div>
            <div class="m-sub">${meta.join('<span class="m-sep">·</span>')}</div>
          </button>`;
        }).join("");
        list.querySelectorAll(".m-row").forEach((el) => {
          el.onclick = () => {
            state.selectedModel = el.dataset.mid;
            list.querySelector(".selected")?.classList.remove("selected");
            el.classList.add("selected");
            renderDetailPane();
            if (matchMedia("(max-width:980px)").matches) $("detailPane").scrollIntoView({block:"start"});
            renderFamilyStrip();
          };
        });
      }
      if (items.length) renderDetailPane();
      else $("detailPane").textContent = total ? "Clear filters or try a different search." : "Loading models…";
    }

    async function showConversion(id) {
      await refreshCatalog(true);
      if (!state.catalog.some(m => m.id === id)) return;
      $("clearFilters").click();
      state.selectedModel = id;
      renderStudio();
      $("modelList").querySelector(".selected")?.scrollIntoView({block: "nearest"});
    }

    $("convertClose").onclick = () => $("convertDialog").close();
    async function openConverter(m) {
      const dialog = $("convertDialog"), options = $("convertOptions");
      $("convertSource").textContent = m.files.find(f => f.role === "target" && f.present)?.name || m.title;
      options.textContent = "Checking the GGUF and available disk space…";
      dialog.showModal();
      const request = (params = {}) => api("/api/convert", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model: m.id, ...params}),
      });
      try {
        const {choices} = await request();
        if (!dialog.open || state.selectedModel !== m.id) return;
        options.innerHTML = choices.map(c => {
          const engine = c.engine === "basalt" ? "Basalt" : "Strata";
          const label = c.present ? "View " + engine + " model" :
            (c.engine === "basalt" ? "Convert to Basalt" : "Prepare for Strata");
          return `<article>
            <strong>${engine}</strong>
            <p>${esc(c.detail)}</p>
            ${c.present ? "" : `<p class="convert-cost">${c.download_gb} GB download · ~${c.disk_gb} GB extra disk · ${c.free_gb} GB free</p>`}
            ${c.enough_space ? "" : '<p class="convert-error">Not enough disk space. Leave 1 GB free after conversion.</p>'}
            <button type="button" class="btn ${engine === "Basalt" ? "primary" : ""}" ${c.enough_space ? "" : "disabled"}>${label}</button>
          </article>`;
        }).join("");
        options.querySelectorAll("button").forEach((btn, index) => {
          const {target, present, disk_gb, download_gb} = choices[index];
          btn.onclick = async () => {
            if (present) {
              dialog.close();
              return showConversion(target);
            }
            options.querySelectorAll("button").forEach(b => b.disabled = true);
            try {
              await request({target, disk_gb, download_gb});
              state.converting = target;
              dialog.close();
              pollState();
            } catch (e) { options.textContent = e.message; }
          };
        });
      } catch (e) { options.textContent = e.message; }
    }

    function renderDetailPane() {
      const pane = $("detailPane");
      const m = state.catalog.find((x) => x.id === state.selectedModel) || state.catalog[0];
      if (!m) {
        pane.innerHTML = '<div style="color:var(--muted)">Loading catalog…</div>';
        return;
      }
      const gpuTot = Number(m.gpu_total_gib) || state.data?.gpu?.mem_total / 1024 || 0;
      const {loadedEntry, parkedEntry, running: activeRunning} = modelResidency(state.data, m.id);
      const activeLoading = Boolean(
        (loadedEntry && loadedEntry.state === "starting")
        || (!loadedEntry && !parkedEntry && state.data?.server?.model_id === m.id && state.data?.server?.state === "starting")
      );
      const activeSwitching = switchingModels.has(m.id);
      const livePlan = (activeRunning && state.data?.server?.model_id === m.id) ? state.data.server.plan : null;
      const dispVram = Number(
        (livePlan && livePlan.needed_gib != null)
          ? livePlan.needed_gib
          : (loadedEntry && loadedEntry.planned_gib != null
              ? loadedEntry.planned_gib
              : (m.fits_now && m.vram_gib_now != null ? m.vram_gib_now : m.vram_gib))
      );
      const dispKv = Number(
        (livePlan && livePlan.kv_gib != null)
          ? livePlan.kv_gib
          : (m.fits_now && m.kv_gib_now != null ? m.kv_gib_now : m.kv_gib)
      );
      const dispCtx = (livePlan && livePlan.context)
        ? livePlan.context
        : (loadedEntry && loadedEntry.context
            ? loadedEntry.context
            : (m.fits_now && m.context_fit_now > 0 ? m.context_fit_now : m.context_fit_gpu));
      const dispKvLabel = (livePlan && livePlan.kv_label)
        ? livePlan.kv_label
        : ((m.fits_now && m.kv_label_now) ? m.kv_label_now : (m.kv_label || "auto"));
      const pctModel = gpuTot ? Math.min(100, Math.round((Math.max(0, dispVram - dispKv) / gpuTot) * 100)) : 0;
      const pctKv = gpuTot ? Math.min(100 - pctModel, Math.round((dispKv / gpuTot) * 100)) : 0;
      const fileRows = (m.files || []).map((f) => {
        const st = f.present
          ? (f.reused_from ? `<span class="pill accent">Reused (${esc(f.reused_from)})</span>` : '<span class="pill good">Installed</span>')
          : '<span class="pill warn">Download</span>';
        return `<tr><td class="mono">${esc(f.name)}</td><td>${esc(f.role)}</td><td class="mono">${f.gb} GB</td><td>${st}</td></tr>`;
      }).join("");

      const actionLabel = parkedEntry
        ? "Load from RAM"
        : (m.ready ? "Load Model" : (m.missing_gb > 0 ? `Download (${m.missing_gb} GB) & Load` : "Install Engine & Load"));
      const storageLabel = parkedEntry
        ? `In RAM (${fmtGiB(parkedEntry.locked_bytes)})`
        : (m.ready
          ? (m.reused_gb > 0 ? "Ready · Reused" : "Ready on disk")
          : (m.missing_gb > 0 ? `${m.missing_gb} GB to download` : "Engine setup needed"));
      const storageSub = m.reused_from && m.reused_from.length
        ? `From ${m.reused_from.join(", ")}`
        : `${m.total_gb} GB total`;
      const resEnabled = Boolean(state.data?.residency?.enabled);
      const hasGGUF = (m.engine.startsWith("llama_") || m.engine === "strata") &&
        m.files?.some(f => f.role === "target" && f.present && /\.gguf$/i.test(f.name));

      pane.innerHTML = `
        <div class="detail-head">
          <div class="detail-eyebrow">
            <span>${esc(m.family_label)} · ${esc(m.engine_label)} · <span class="mono">${esc(m.quant_badge)}</span></span>
            ${m.is_default ? '<span class="pill good">Recommended</span>' : ""}
            ${activeRunning ? `<span class="pill good">Loaded${loadedEntry?.gpu_names?.length ? ` · ${esc(loadedEntry.gpu_names.join(" + "))}` : ""}</span>` : ""}
            ${activeLoading ? '<span class="pill warn">Loading…</span>' : ""}
            ${!activeRunning && !activeLoading && parkedEntry ? '<span class="pill accent">Parked in RAM</span>' : ""}
            <button type="button" class="api-id-btn" id="btnCopyModelId" title="Copy API model ID for /v1/chat/completions">${esc(m.id)}</button>
          </div>
          <h3 class="detail-title">${esc(m.title)}</h3>
          <p class="detail-tagline">${esc(m.tagline)}</p>
        </div>

        <div class="detail-cta-row">
          <button type="button" class="btn ${activeRunning ? "good" : "primary"}" id="btnLoadSelected" ${activeRunning ? "" : (!m.fits_gpu || activeLoading || activeSwitching ? "disabled" : "")}>
            ${activeLoading ? "Loading…" : (activeRunning ? "View telemetry" : esc(actionLabel))}
          </button>
          ${activeRunning && resEnabled ? `<button type="button" class="btn" id="btnParkSelected" ${loadedEntry?.active ? "disabled" : ""}>Park in RAM</button>` : ""}
          ${parkedEntry && resEnabled ? `<button type="button" class="btn" id="btnReleaseSelected" ${parkedEntry.state === "parking" ? "disabled" : ""}>Free RAM</button>` : ""}
          <button type="button" class="btn" id="btnTuneSelected">${(state.data && state.data.settings && state.data.settings.model_settings && state.data.settings.model_settings[m.id]) ? "Tune Settings… (Tuned)" : "Tune Settings…"}</button>
          ${hasGGUF ? '<button type="button" class="btn" id="btnConvert">GGUF converter…</button>' : ""}
        </div>

        ${!m.fits_gpu ? `<div class="err-banner">${esc(m.fit_error || "Exceeds selected GPU VRAM or architecture requirements.")}</div>` : ""}

        <div class="detail-stats">
          <div class="detail-stat">
            <div class="k">VRAM Footprint</div>
            <div class="v">${dispVram.toFixed(1)} / ${gpuTot ? gpuTot.toFixed(1) : "—"} GiB</div>
            <div class="s">${esc(dispKvLabel)} KV</div>
          </div>
          <div class="detail-stat">
            <div class="k">${activeRunning ? "Active Context" : "Context on GPU"}</div>
            <div class="v">${fmtCtx(dispCtx)}</div>
            <div class="s">KV ~${dispKv.toFixed(1)} GiB</div>
          </div>
          <div class="detail-stat">
            <div class="k">Storage</div>
            <div class="v" style="font-size:13px">${esc(storageLabel)}</div>
            <div class="s">${esc(storageSub)}</div>
          </div>
        </div>

        <div class="vram-bar-wrap">
          <div class="vram-bar">
            <div class="vram-seg-model" style="width:${pctModel}%"></div>
            <div class="vram-seg-kv" style="width:${pctKv}%"></div>
          </div>
          <div class="chart-legend" style="margin-top:0">
            <span class="leg-item"><i class="leg-dot" style="background:var(--data)"></i>Weights &amp; runtime (${Math.max(0, dispVram - dispKv).toFixed(1)} GiB)</span>
            <span class="leg-item"><i class="leg-dot" style="background:var(--sub)"></i>KV cache (${dispKv.toFixed(1)} GiB)</span>
          </div>
        </div>

        <div class="detail-notes">
          <p class="detail-note-text">${esc(m.why_choose)}</p>
          <div class="pros-grid">
            <div class="pros-box good"><strong>Best For</strong>${esc(m.best_for)}</div>
            <div class="pros-box warn"><strong>Trade-Off</strong>${esc(m.tradeoff)}</div>
          </div>
        </div>

        <details class="disclosure"${!m.ready ? " open" : ""}>
          <summary>Files &amp; reuse plan (${(m.files || []).length} files · ${m.reused_gb > 0 ? `${m.reused_gb} GB reused` : `${m.total_gb} GB`})</summary>
          <div class="disc-body" style="padding:4px 10px 8px;overflow-x:auto">
            <table class="tbl"><thead><tr><th>File</th><th>Role</th><th>Size</th><th>Status</th></tr></thead><tbody>${fileRows}</tbody></table>
          </div>
        </details>
      `;

      const copyIdBtn = $("btnCopyModelId");
      if (copyIdBtn) {
        copyIdBtn.onclick = () => copyText(m.id, `Copied model ID: ${m.id}`);
      }
      const loadBtn = $("btnLoadSelected");
      if (loadBtn) {
        loadBtn.onclick = () => {
          if (activeRunning) {
            inspectRunningModel(m.id);
            return;
          }
          switchAndLoadModel(m, loadBtn);
        };
      }
      const parkBtn = $("btnParkSelected");
      if (parkBtn) {
        parkBtn.onclick = () => memoryAction("unload", loadedEntry?.id || m.id);
      }
      const releaseBtn = $("btnReleaseSelected");
      if (releaseBtn) {
        releaseBtn.onclick = () => memoryAction("release", parkedEntry?.id || m.id);
      }
      const tuneBtn = $("btnTuneSelected");
      if ($("btnConvert")) $("btnConvert").onclick = () => openConverter(m);
      if (tuneBtn) {
        tuneBtn.onclick = () => openSettings("tuning", m.id);
      }
    }

    const switchingModels = new Set();
    function syncLoadSelectedButton() {
      const btn = $("btnLoadSelected");
      if (!btn || !state.data) return;
      const m = state.catalog.find((x) => x.id === state.selectedModel) || state.catalog[0];
      if (!m) return;
      const {loadedEntry, parkedEntry, running} = modelResidency(state.data, m.id);
      const loading = Boolean(
        (loadedEntry && loadedEntry.state === "starting")
        || (!loadedEntry && !parkedEntry && state.data?.server?.model_id === m.id && state.data?.server?.state === "starting")
      );
      btn.disabled = running ? false : (!m.fits_gpu || loading || switchingModels.has(m.id));
    }

    async function switchAndLoadModel(m, btn) {
      switchingModels.add(m.id);
      try {
        if (btn) btn.disabled = true;
        const res = await api("/api/switch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: m.id, auto_download: true }),
        });
        state.inspectModel = m.id;
        toast(res.message || `Loading ${m.short}`, "good");
        setView("telemetry");
        pollState();
      } catch (e) {
        toast("Error: " + e.message, "bad");
      } finally {
        switchingModels.delete(m.id);
        if (btn && btn.isConnected) {
          if (btn === $("btnLoadSelected")) {
            syncLoadSelectedButton();
          } else {
            const {loadedEntry, parkedEntry} = modelResidency(state.data, m.id);
            const starting = Boolean(
              (loadedEntry && loadedEntry.state === "starting")
              || (!loadedEntry && !parkedEntry && state.data?.server?.model_id === m.id && state.data?.server?.state === "starting")
            );
            btn.disabled = starting;
          }
        }
      }
    }

    // =========================================================================
    // LIVE TELEMETRY RENDERING (PRESERVED AS-IS)
    // =========================================================================
    function fmtTok(n) {
      if (n == null || isNaN(n)) return "—";
      const v = Number(n);
      if (v >= 1_000_000) return (v / 1_000_000).toFixed(2) + "M";
      if (v >= 10_000) return (v / 1_000).toFixed(1) + "K";
      return Math.round(v).toLocaleString();
    }

    function fmtSec(s) {
      if (s == null || isNaN(s)) return "—";
      const v = Number(s);
      if (v >= 3600) return `${Math.floor(v / 3600)}h ${Math.floor((v % 3600) / 60)}m`;
      if (v >= 60) return `${Math.floor(v / 60)}m ${Math.round(v % 60)}s`;
      if (v >= 10) return `${v.toFixed(1)}s`;
      return `${v.toFixed(2)}s`;
    }

    function sessionModel(d) {
      const mid = (d.server.state === "running" || d.server.state === "starting")
        ? (d.server.model_id || d.telemetry_model_id)
        : d.active_model_id;
      if (mid === d.active_model_id) return d.active_model?.short || mid || "—";
      const loaded = (d.residency?.loaded || []).find((x) => x.id === mid || x.model === mid);
      if (loaded?.short) return loaded.short;
      return state.catalog.find(item => item.id === mid)?.short || mid || "—";
    }

    function renderTelemetry(d) {
      const m = d.metrics || {};
      const res = d.residency || {};
      const loaded = res.loaded || [];
      const fresh = d.server.state === "running" && freshEngine(m);
      const live = fresh ? m.live || {} : {};
      $("dataAge").textContent = state.frozen ? "Paused · " + clockText(m.sampled_at) :
        d.server.state === "running" ? (fresh ? "Live" : "Waiting for engine data") :
        (d.server.state === "stopped" && res.enabled ? "Standby · loads on demand" : d.server.state);
      $("requestLoad").textContent = fresh ? `${live.running || 0} running · ${live.waiting || 0} queued` : "No live requests";
      const tot = m.totals || {};
      const kvp = fresh ? m.kv_pool || {} : {};
      const engInfo = m.engine_info || {};
      const hwExt = m.hardware_ext || {};
      const hwGpu = hwExt.gpu || {};
      const hwHost = hwExt.host || {};
      const srv = d.server || {};

      // Top Ribbon (+ compact switcher ONLY when 2+ models are concurrently loaded in VRAM)
      const focusedId = d.telemetry_model_id || srv.api_model_id || srv.model_id || d.active_model_id;
      const modelTabs = $("telemModelTabs");
      if (loaded.length > 1) {
        $("kpiModel").classList.add("hidden");
        modelTabs.classList.remove("hidden");
        const tabHtml = loaded.map((item) => {
          const active = item.id === focusedId;
          const gpuBit = item.gpu_names?.length ? ` · ${item.gpu_names[0]}` : "";
          return `<button type="button" class="chip${active ? " active" : ""}" data-telem-model="${esc(item.id)}" aria-pressed="${active}">${esc((item.short || item.id) + gpuBit)}</button>`;
        }).join("");
        if (modelTabs.dataset.render !== tabHtml) {
          modelTabs.innerHTML = tabHtml;
          modelTabs.dataset.render = tabHtml;
        }
      } else {
        $("kpiModel").classList.remove("hidden");
        modelTabs.classList.add("hidden");
        $("kpiModel").textContent = sessionModel(d);
      }
      $("kpiEngine").textContent = srv.engine_label || (d.active_model && d.families[d.active_model.family]?.engine_label) || "—";
      $("kpiApi").textContent = d.api_url || "—";
      const act = srv.state !== "running" ? (srv.state === "stopped" && res.enabled ? "standby" : (srv.state || "stopped")) : (fresh ? live.activity || "idle" : "waiting");
      const actPill = $("liveActivityPill");
      actPill.className = "pill " + (act === "decode" ? "good" : act === "prefill" ? "accent" : act === "starting" ? "warn" : "");
      const pfPct = act === "prefill" && live.prefill_progress != null
        ? Math.round(Math.max(0, Math.min(1, Number(live.prefill_progress))) * 100)
        : null;
      const pfTilde = live.prefill_total_approx ? "~" : "";
      const pfTokText = live.prefill_done != null && live.prefill_total != null
        ? `${fmtTok(live.prefill_done)} / ${pfTilde}${fmtTok(live.prefill_total)} tok`
        : (live.prefill_done != null ? `${fmtTok(live.prefill_done)} tok` : "");
      let actLabel = act.toUpperCase();
      if (pfPct != null) actLabel += ` ${pfPct}%`;
      actPill.textContent = actLabel;
      const phaseBits = [];
      if (act === "prefill") {
        if (pfTokText) phaseBits.push(pfTokText);
        if (live.prefill_eta_s != null) phaseBits.push(`ETA ~${fmtSec(live.prefill_eta_s)}`);
        if (!phaseBits.length && live.phase) phaseBits.push(live.phase);
      } else if (live.phase) {
        phaseBits.push(live.phase);
      }
      $("livePhaseText").textContent = phaseBits.length ? `· ${phaseBits.join(" · ")}` : "";
      $("uptimeText").textContent = srv.uptime ? `Up ${fmtSec(srv.uptime)}` : "";

      // 6 Primary KPI Cards
      const showLiveDec = (live.gen_tps || 0) > 0.1;
      const decDisplay = showLiveDec ? live.gen_tps : (tot.avg_gen_tps || tot.last_gen_tps || 0);
      $("kpiDecMode").textContent = showLiveDec ? (state.frozen ? "PAUSED" : "LIVE") : (tot.avg_gen_tps ? "AVG" : "IDLE");
      $("kpiDecode").innerHTML = `${Number(decDisplay).toFixed(1)} <span style="font-size:12px;font-weight:600;color:var(--muted)">t/s</span>`;
      $("kpiDecodeSub").textContent = `Avg ${tot.avg_gen_tps != null ? tot.avg_gen_tps.toFixed(1) : "—"} · Peak ${(tot.peak_gen_tps || 0).toFixed(1)} t/s`;

      const pfKpiPct = $("kpiPrefillPct");
      const pfKpiTrack = $("kpiPrefillTrack");
      const pfKpiBar = $("kpiPrefillBar");
      const pfStrip = $("prefillStrip");
      if (act === "prefill") {
        const pfRate = (live.prompt_tps || 0) > 0.5 ? `${Math.round(live.prompt_tps).toLocaleString()} t/s` : "";
        if (pfPct != null) {
          pfKpiPct.textContent = `${pfPct}%`;
          $("kpiTtft").innerHTML = pfRate
            ? `${pfPct}% <span style="font-size:12px;font-weight:600;color:var(--muted)">${pfRate}</span>`
            : `${pfPct}%`;
          pfKpiTrack.classList.remove("hidden");
          pfKpiBar.classList.remove("indeterminate");
          pfKpiBar.style.width = `${pfPct}%`;
        } else {
          pfKpiPct.textContent = "LIVE";
          $("kpiTtft").textContent = pfRate || "Prefilling…";
          pfKpiTrack.classList.remove("hidden");
          pfKpiBar.classList.add("indeterminate");
        }
        const pfSubBits = [];
        if (pfTokText) pfSubBits.push(pfTokText);
        if (live.prefill_eta_s != null) pfSubBits.push(`ETA ${fmtSec(live.prefill_eta_s)}`);
        else if (live.prefill_elapsed_s != null && live.prefill_elapsed_s >= 0.5) pfSubBits.push(`${fmtSec(live.prefill_elapsed_s)} elapsed`);
        if (!pfSubBits.length && tot.avg_prompt_tps != null) pfSubBits.push(`Avg ${Math.round(tot.avg_prompt_tps).toLocaleString()} t/s`);
        $("kpiTtftSub").textContent = pfSubBits.join(" · ") || "Processing prompt…";

        // Inline Prefill Progress Strip inside Inference Telemetry panel
        pfStrip.classList.remove("hidden");
        $("prefillStripPct").textContent = pfPct != null ? `Prefill ${pfPct}%` : "Prefilling prompt…";
        $("prefillStripTokens").textContent = pfTokText ? `· ${pfTokText}` : "";
        const stripMeta = [];
        if (pfRate) stripMeta.push(pfRate);
        if (live.prefill_elapsed_s != null && live.prefill_elapsed_s >= 0.5) stripMeta.push(`${fmtSec(live.prefill_elapsed_s)} elapsed`);
        if (live.prefill_eta_s != null) stripMeta.push(`ETA ~${fmtSec(live.prefill_eta_s)}`);
        $("prefillStripMeta").textContent = stripMeta.join(" · ");
        const stripBar = $("prefillStripBar");
        if (pfPct != null) {
          stripBar.classList.remove("indeterminate");
          stripBar.style.width = `${pfPct}%`;
        } else {
          stripBar.classList.add("indeterminate");
        }
      } else {
        pfKpiPct.textContent = "";
        pfKpiTrack.classList.add("hidden");
        pfKpiBar.classList.remove("indeterminate");
        pfKpiBar.style.width = "0%";
        pfStrip.classList.add("hidden");
        $("kpiTtft").textContent = tot.ttft_avg_s != null ? fmtSec(tot.ttft_avg_s) : (tot.avg_prompt_tps ? `${Math.round(tot.avg_prompt_tps).toLocaleString()} t/s` : "—");
        const ttftBits = [];
        if (tot.ttft_p50_s != null) ttftBits.push(`P50 ${fmtSec(tot.ttft_p50_s)}`);
        if (tot.ttft_p95_s != null) ttftBits.push(`P95 ${fmtSec(tot.ttft_p95_s)}`);
        if (tot.avg_prompt_tps != null) ttftBits.push(`Avg ${Math.round(tot.avg_prompt_tps).toLocaleString()} t/s`);
        $("kpiTtftSub").textContent = ttftBits.join(" · ") || "Waiting for prefill";
      }

      $("kpiCacheHit").textContent = tot.prefix_hit_rate_pct != null ? `${tot.prefix_hit_rate_pct.toFixed(1)}%` : "—";
      $("kpiCacheSub").textContent = tot.cached_tokens
        ? `${fmtTok(tot.cached_tokens)} / ${fmtTok(tot.prompt_tokens)} cached${tot.cache_saved_s ? ` · ~${fmtSec(tot.cache_saved_s)} saved` : ""}`
        : "No cached prompt tokens yet";

      const meanAcc = tot.mean_accept || live.mean_accept || 0;
      const perPos = m.per_pos || [];
      const liveAccPct = live.accept_pct || (perPos.length ? (perPos.reduce((a, b) => a + (Number(b) || 0), 0) / perPos.length) : 0);
      if (tot.drafted) {
        $("kpiAccept").textContent = `${(tot.accept_pct || 0).toFixed(1)}%`;
        $("kpiSpecSub").textContent = `${fmtTok(tot.accepted)}/${fmtTok(tot.drafted)} tok${meanAcc ? ` · ${meanAcc.toFixed(2)} tok/step` : ""}`;
      } else if (liveAccPct > 0) {
        $("kpiAccept").textContent = `${liveAccPct.toFixed(1)}%`;
        $("kpiSpecSub").textContent = `Live${meanAcc ? ` · ${meanAcc.toFixed(2)} tok/step` : ((srv.plan && srv.plan.spec_type) ? ` · ${srv.plan.spec_type}` : "")}`;
      } else {
        $("kpiAccept").textContent = meanAcc ? `${meanAcc.toFixed(2)}x` : "—";
        $("kpiSpecSub").textContent = (srv.plan && srv.plan.spec_type) ? `Spec: ${srv.plan.spec_type}` : "Speculative off / idle";
      }

      const kvActPct = kvp.active_pct != null ? kvp.active_pct : (live.kv_active_pct || 0);
      const kvCachePct = kvp.cache_pct != null ? kvp.cache_pct : (live.kv_cache_pct || 0);
      $("kpiKvType").textContent = kvp.kv_dtype || (srv.plan && srv.plan.kv_label) || "";
      $("kpiKv").textContent = live.kv_pct == null ? "—" : `${live.kv_pct.toFixed(1)}%`;
      $("kvBarActive").style.width = `${Math.min(100, kvActPct)}%`;
      $("kvBarCache").style.width = `${Math.min(100 - Math.min(100, kvActPct), kvCachePct)}%`;
      $("kpiKvSub").textContent = `${fmtTok(kvp.active_tokens || 0)} act · ${fmtTok(kvp.cache_tokens || 0)} warm / ${fmtTok(kvp.total || live.kv_capacity || 0)}`;

      $("kpiTokens").textContent = `${fmtTok(tot.gen_tokens || 0)} out`;
      const finSummary = Object.entries(tot.finish_reasons || {}).map(([k, v]) => `${v} ${k}`).join(", ");
      $("kpiReqs").textContent = `${tot.requests || 0} reqs${finSummary ? ` (${finSummary})` : ""}${tot.tpot_avg_ms ? ` · ${tot.tpot_avg_ms} ms/t` : ""}`;

      // Throughput Header
      $("liveGenTps").textContent = live.gen_tps == null ? "—" : live.gen_tps.toFixed(1);
      $("livePromptTps").textContent = live.prompt_tps == null ? "—" : Math.round(live.prompt_tps).toLocaleString();
      $("avgGenTps").textContent = tot.avg_gen_tps != null ? `${tot.avg_gen_tps.toFixed(1)} t/s` : "—";
      $("peakTps").textContent = `${(tot.peak_gen_tps || 0).toFixed(1)} t/s`;
      $("tpotVal").textContent = tot.tpot_avg_ms != null ? `${tot.tpot_avg_ms.toFixed(2)} ms` : "—";

      // GPU & System Panel — never mix sensors from two different GPUs on multi-GPU hosts.
      // When the running engine reports its own NVML GPU telemetry (Basalt / Strata), anchor every
      // sensor (title, VRAM, clocks, util, power, temp, breakdown) to that exact engine GPU.
      const monGpu = d.telemetry_gpu || d.gpu || {};
      const useEngineGpu = (srv.state === "running" || srv.state === "starting") && Boolean(hwGpu.engine_gpu);
      let gpu = monGpu;
      if (useEngineGpu) {
        const allGpus = d.all_gpus || [];
        const hwNameLow = (hwGpu.name || "").toLowerCase();
        const hwTot = hwGpu.mem_total_mib || 0;
        const cardMatches = (c) => {
          if (!c) return false;
          if (hwNameLow && c.name) return String(c.name).toLowerCase() === hwNameLow;
          if (hwTot > 0 && c.mem_total) return Math.abs(c.mem_total - hwTot) / Math.max(c.mem_total, hwTot) <= 0.12;
          return true;
        };
        if (!cardMatches(monGpu)) {
          gpu = allGpus.find(cardMatches) || {};
        }
      }
      const memUsedMib = useEngineGpu
        ? (hwGpu.mem_used_mib != null ? hwGpu.mem_used_mib : (gpu.mem_used || 0))
        : (gpu.mem_used != null ? gpu.mem_used : (hwGpu.mem_used_mib || 0));
      const memTotMib = useEngineGpu
        ? (hwGpu.mem_total_mib != null ? hwGpu.mem_total_mib : (gpu.mem_total || 0))
        : (gpu.mem_total != null ? gpu.mem_total : (hwGpu.mem_total_mib || 0));
      const usedG = (memUsedMib / 1024).toFixed(1);
      const totG = (memTotMib / 1024).toFixed(1);
      const vramPct = memTotMib > 0 ? Math.min(100, Math.round((memUsedMib / memTotMib) * 100)) : 0;
      $("gpuPanelTitle").textContent = (useEngineGpu ? (hwGpu.short_name || gpu.short_name || hwGpu.name || gpu.name) : (gpu.short_name || gpu.name || hwGpu.short_name || hwGpu.name)) || "GPU & System";
      $("gpuBackendPill").textContent = (d.gpu_selection?.backend || "auto").toUpperCase();
      $("gpuVramText").textContent = memTotMib > 0 ? `${usedG} / ${totG} GiB (${vramPct}%)` : "—";

      const vp = hwGpu.vram_parts;
      if (vp && memTotMib > 0) {
        const totGiB = memTotMib / 1024;
        const pExp = Math.min(100, ((vp.experts_gib || 0) / totGiB) * 100);
        const pKv = Math.min(100 - pExp, ((vp.kv_gib || 0) / totGiB) * 100);
        const pOth = Math.min(100 - pExp - pKv, ((vp.other_gib || 0) / totGiB) * 100);
        $("gpuVramLabel").textContent = "VRAM Breakdown (Experts · KV · Dense)";
        $("gpuVramFill").style.width = `${pExp.toFixed(1)}%`;
        $("gpuVramKv").style.width = `${pKv.toFixed(1)}%`;
        $("gpuVramOther").style.width = `${pOth.toFixed(1)}%`;
        $("vramPartsLegend").innerHTML = `
          <span class="leg-item"><i class="leg-dot" style="background:var(--data)"></i>Experts ${vp.experts_gib} GiB</span>
          <span class="leg-item"><i class="leg-dot" style="background:var(--sub)"></i>KV ${vp.kv_gib} GiB</span>
          <span class="leg-item"><i class="leg-dot" style="background:var(--good)"></i>Dense/Other ${vp.other_gib} GiB</span>`;
      } else {
        $("gpuVramLabel").textContent = "VRAM Usage";
        $("gpuVramFill").style.width = `${vramPct}%`;
        $("gpuVramKv").style.width = "0%";
        $("gpuVramOther").style.width = "0%";
        $("vramPartsLegend").innerHTML = "";
      }

      const smClk = hwGpu.sm_clock || gpu.sm_clock;
      const memClk = hwGpu.mem_clock || gpu.mem_clock;
      const pcieGen = hwGpu.pcie_gen || gpu.pcie_gen;
      const pcieW = hwGpu.pcie_width || gpu.pcie_width;
      $("gpuClockPill").textContent = smClk ? `${smClk} MHz${pcieGen ? ` · PCIe ${pcieGen}x${pcieW || "?"}` : ""}` : (gpu.source || "GPU");

      const utilVal = useEngineGpu ? (hwGpu.util != null ? hwGpu.util : gpu.util) : (gpu.util != null ? gpu.util : hwGpu.util);
      const pwrVal = useEngineGpu ? (hwGpu.power != null ? hwGpu.power : gpu.power) : (gpu.power != null ? gpu.power : hwGpu.power);
      const pwrLim = hwGpu.power_limit || gpu.power_limit;
      const tempVal = useEngineGpu ? (hwGpu.temp != null ? hwGpu.temp : gpu.temp) : (gpu.temp != null ? gpu.temp : hwGpu.temp);
      const fanVal = gpu.fan, rpm = gpu.fan_rpm;
      $("gpuUtil").textContent = utilVal != null ? `${Math.round(utilVal)}%` : "—";
      $("gpuUtilSub").textContent = hwGpu.throttle ? `Throttle: ${hwGpu.throttle}` : "No thermal throttle";
      const histEnd = Number.isFinite(m.sampled_at) ? m.sampled_at : null;
      const winPowers = (m.history || [])
        .filter(p => (histEnd == null || (p.t >= histEnd - state.chartWindow && p.t <= histEnd + .1)) && Number.isFinite(p.power))
        .map(p => p.power);
      const pwrPeak = winPowers.length ? Math.max(...winPowers, pwrVal ?? 0) : pwrVal;
      $("gpuPower").textContent = pwrVal != null ? `${Math.round(pwrVal)} W` : "—";
      $("gpuPowerSub").textContent = pwrLim
        ? `Limit ${Math.round(pwrLim)} W (${pwrVal != null ? Math.round(100 * pwrVal / pwrLim) : 0}%)`
        : (pwrVal != null ? `Peak ${Math.round(pwrPeak)} W · Limit n/a` : "—");
      $("gpuTemp").textContent = tempVal != null ? `${Math.round(tempVal)} °C` : "—";
      $("gpuFanSub").textContent = [
        Number.isFinite(gpu.coolant_temp) && `Coolant ${gpu.coolant_temp} °C`,
        Number.isFinite(gpu.flow_lph) && `${gpu.flow_lph} L/h`,
        fanVal != null ? `Fan ${Math.round(fanVal)}%` : rpm == null && "Fan unavailable",
        rpm != null && `${Math.round(rpm)} RPM`,
      ].filter(Boolean).join(" · ");
      $("gpuClocks").textContent = smClk ? `${smClk} MHz` : "—";
      const pcieIo = hwGpu.pcie_rx_mb != null ? `RX ${hwGpu.pcie_rx_mb.toFixed(0)} / TX ${(hwGpu.pcie_tx_mb || 0).toFixed(0)} MB/s` : (memClk ? `Mem ${memClk} MHz` : "—");
      $("gpuPcieSub").textContent = pcieIo;

      const ramTot = hwHost.ram_total_gib || (d.host && d.host.ram_total_gib);
      const ramUsed = hwHost.ram_used_gib != null ? hwHost.ram_used_gib : (ramTot && d.host && d.host.ram_avail_gib != null ? +(ramTot - d.host.ram_avail_gib).toFixed(1) : null);
      const parkedBytes = d.residency?.ram_used_bytes || 0;
      const ramPctTxt = ramUsed != null && ramTot ? `${Math.round(100 * ramUsed / ramTot)}% used` : "System RAM";
      $("hostRamVal").textContent = ramUsed != null && ramTot ? `${ramUsed} / ${ramTot} GiB` : (ramTot ? `${ramTot} GiB` : "—");
      $("hostRamSub").textContent = parkedBytes > 0 ? `${ramPctTxt} · ${fmtGiB(parkedBytes)} parked` : ramPctTxt;
      $("hostCpuVal").textContent = hwHost.cpu_pct != null ? `${hwHost.cpu_pct.toFixed(0)}% CPU` : (d.host && d.host.cpu_cores ? `${d.host.cpu_cores} cores` : "—");
      $("hostIoSub").textContent = hwHost.disk_read_mb != null ? `Disk ${hwHost.disk_read_mb.toFixed(1)} MB/s` : (d.host && d.host.cpu_cores ? `${d.host.cpu_cores} CPU cores` : "—");
      const vg = d.vram_guard || {};
      $("planSummaryLine").textContent = srv.plan_text
        ? `Active plan: ${srv.plan_text}`
        : (res.enabled ? "Standby — models load on demand when requested or started from Presets / Models." : "Server stopped — pick a model or click Start.");
      const vgBanner = $("vramGuardBanner");
      const vgBtn = $("btnVramGuardRestart");
      if (vg.message) {
        $("vramGuardText").textContent = `⚠ ${vg.message}`;
        vgBanner.classList.remove("hidden");
        vgBtn.classList.toggle("hidden", !vg.restart_pending);
      } else {
        $("vramGuardText").textContent = "";
        vgBanner.classList.add("hidden");
        vgBtn.classList.add("hidden");
      }

      // Charts
      renderCharts(d, pwrLim);

      // Active Slots & Engine Internals
      $("slotsBadge").textContent = `${live.running || 0} running · ${live.waiting || 0} queued`;
      const seqs = fresh ? m.seqs || [] : [];
      $("slotList").innerHTML = seqs.length
        ? seqs.map((s) => {
            const isRun = s.state === "running";
            const phaseLow = String(s.phase || "").toLowerCase();
            const isSlotPrefill = isRun && ["prefill", "prefilling", "reading"].includes(phaseLow);
            const slotPfPct = isSlotPrefill && s.prefill_progress != null
              ? Math.round(Math.max(0, Math.min(1, Number(s.prefill_progress))) * 100)
              : null;
            const ctxMax = s.n_ctx || kvp.total || 1;
            const ctxUsed = s.ctx_used || s.n_past || 0;
            const cached = Math.min(ctxUsed, s.cached || 0);
            const newTok = Math.max(0, ctxUsed - cached);
            const pCache = Math.min(100, (cached / ctxMax) * 100);
            const pNew = Math.min(100 - pCache, (newTok / ctxMax) * 100);
            const metaBits = [];
            if (isSlotPrefill) {
              if (slotPfPct != null) metaBits.push(`<strong style="color:var(--good)">${slotPfPct}%</strong>`);
              if (s.prefill_tps) metaBits.push(`<strong style="color:var(--good)">${Math.round(s.prefill_tps).toLocaleString()} t/s</strong>`);
              if (s.prefill_eta_s != null) metaBits.push(`ETA ${fmtSec(s.prefill_eta_s)}`);
            } else if (s.tok_s) {
              metaBits.push(`<strong style="color:var(--data)">${s.tok_s} t/s</strong>`);
            }
            if (s.ttft_s != null) metaBits.push(`TTFT ${fmtSec(s.ttft_s)}`);
            if (s.out) metaBits.push(`${fmtTok(s.out)}${s.max_new ? "/" + fmtTok(s.max_new) : ""} out`);
            if (s.draft_len) metaBits.push(`${s.draft_len} tok/step${s.accept_pct != null ? ` (${s.accept_pct}%)` : ""}`);
            const slotFallback = isRun ? (isSlotPrefill ? "Prefilling…" : "Running") : "Idle";
            const slotPfBar = isSlotPrefill && slotPfPct != null
              ? `<div style="display:flex;align-items:center;gap:8px;font-size:11px;color:var(--good)" class="mono">
                  <span>Prefill ${slotPfPct}%</span>
                  <div class="vram-bar thin" style="flex:1"><div class="vram-seg-good" style="width:${slotPfPct}%"></div></div>
                  ${s.prefill_done != null && s.prefill_total != null ? `<span style="color:var(--muted)">${fmtTok(s.prefill_done)} / ${s.prefill_total_approx ? "~" : ""}${fmtTok(s.prefill_total)}</span>` : ""}
                </div>`
              : "";
            return `<div class="slot-card ${isRun ? "active" : ""}">
              <div class="slot-head">
                <div style="display:flex;align-items:center;gap:6px;white-space:nowrap">
                  <strong class="mono">${esc(s.rid || ("Slot " + ((s.id || 0) + 1)))}</strong>
                  <span class="pill ${isSlotPrefill ? "accent" : (isRun ? "good" : (ctxUsed > 0 ? "sub" : ""))}">${esc(slotPfPct != null ? `prefill ${slotPfPct}%` : (s.phase || s.state || "idle"))}</span>
                </div>
                <div class="mono" style="font-size:12px;color:var(--muted)">${metaBits.join(" · ") || slotFallback}</div>
              </div>
              ${slotPfBar}
              <div class="vram-bar thin">
                <div class="vram-seg-good" style="width:${pCache.toFixed(1)}%"></div>
                <div class="vram-seg-model" style="width:${pNew.toFixed(1)}%"></div>
              </div>
              <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:2px 10px;font-size:11px;color:var(--dim)" class="mono">
                <span>Ctx ${fmtTok(ctxUsed)} / ${fmtTok(ctxMax)} (${(100 * ctxUsed / ctxMax).toFixed(1)}%)</span>
                <span>${cached ? `${fmtTok(cached)} cached + ${fmtTok(newTok)} new` : `${fmtTok(newTok)} tokens`}</span>
              </div>
            </div>`;
          }).join("")
        : `<div style="color:var(--dim);font-size:12.5px">No active slots — waiting for requests.</div>`;

      // Engine Internals Grid
      const internals = [];
      if (engInfo.engine === "Basalt") {
        const expMain = engInfo.expert_total
          ? `${fmtTok(engInfo.expert_slots || 0)}/${fmtTok(engInfo.expert_total)}`
          : `${fmtTok(engInfo.expert_slots || 0)} slots`;
        const kvFallback = (srv.plan && srv.plan.kv_k) ? String(srv.plan.kv_k).toUpperCase() : "FP16";
        const specLbl = engInfo.mtp_max ? `MTP-${engInfo.mtp_max}` : "Spec off";
        const slotCount = engInfo.batch_slots || 1;
        internals.push(["Expert Cache (GPU)", expMain, `${((engInfo.expert_cache_mib || 0) / 1024).toFixed(1)} GiB VRAM`]);
        internals.push(["Host Experts (RAM)", `${((engInfo.ram_experts_mib || 0) / 1024).toFixed(1)} GiB`, engInfo.pool_workers ? `${engInfo.pool_workers} worker threads` : "Host RAM tier"]);
        internals.push(["Speculative / KV", `${specLbl} · ${engInfo.kv_dtype || kvFallback}`, `${slotCount} slot${slotCount === 1 ? "" : "s"} · ${tot.decode_gap_last_ms != null ? tot.decode_gap_last_ms + "ms gap" : "0 gaps"}`]);
      } else if (engInfo.engine === "Strata" && srv.plan?.strata_route === "glimmer") {
        const plan = srv.plan;
        internals.push(["Glimmer", (plan.strata_backend || "").toUpperCase(), "Single GPU"]);
        internals.push(["Vision", (plan.vision_mode || "off").toUpperCase(), plan.slots + " slot(s)"]);
        internals.push(["DFlash-2 / KV", plan.spec_type === "dflash2" ? "On" : "Off", engInfo.kv_dtype || plan.kv_label]);
      } else if (engInfo.engine === "Strata") {
        const expMain = engInfo.expert_total
          ? `${fmtTok(engInfo.expert_slots || 0)}/${fmtTok(engInfo.expert_total)}`
          : (engInfo.expert_hit_rate_pct != null ? `${engInfo.expert_hit_rate_pct}% hit rate` : (srv.plan && srv.plan.strata_expert_gpu_pct != null ? `~${srv.plan.strata_expert_gpu_pct}% GPU` : "Dynamic"));
        const strataBe = (srv.plan && srv.plan.strata_backend) ? String(srv.plan.strata_backend).toUpperCase() : "";
        const expSub = engInfo.expert_cache_mib
          ? `${(engInfo.expert_cache_mib / 1024).toFixed(1)} GiB VRAM${engInfo.expert_hit_rate_pct != null ? ` · ${engInfo.expert_hit_rate_pct}% hit` : ""}`
          : (strataBe || (engInfo.backend ? engInfo.backend.toUpperCase() : "HIP / CUDA"));
        internals.push(["Expert Cache (GPU)", expMain, expSub]);
        internals.push(["Host / PLE (RAM)", engInfo.ram_experts_mib ? `${(engInfo.ram_experts_mib / 1024).toFixed(1)} GiB experts` : `PLE-${((srv.plan && srv.plan.strata_ple) || "q4").toUpperCase()}`, (srv.plan && srv.plan.strata_placement) ? srv.plan.strata_placement : "host memory"]);
        internals.push(["Speculative / KV", `${engInfo.mtp_max ? "MTP-" + engInfo.mtp_max : "MTP off"} · ${engInfo.kv_dtype || "INT8"}`, `${engInfo.batch_slots || (srv.plan && srv.plan.slots) || 1} slot${(engInfo.batch_slots || 1) === 1 ? "" : "s"}`]);
      } else if (engInfo.engine === "q27") {
        internals.push(["KV Checkpoints", kvp.checkpoints != null ? String(kvp.checkpoints) : "—", kvp.evicted != null ? `${kvp.evicted} evicted` : "64-tok pages"]);
        internals.push(["Target Concurrency", engInfo.target_seqs ? `${engInfo.target_seqs} seqs` : "Auto", engInfo.blocked ? `Blocked: ${engInfo.blocked}` : "No contention"]);
        internals.push(["Decode Busy", tot.decode_busy_s != null ? fmtSec(tot.decode_busy_s) : "—", `${tot.preemptions || 0} preemptions`]);
      } else {
        internals.push(["Engine", m.engine || srv.engine || "—", srv.backend ? srv.backend.toUpperCase() : "—"]);
        internals.push(["Batch Slots", String(engInfo.batch_slots || (srv.plan && srv.plan.slots) || 1), kvp.kv_dtype || (srv.plan && srv.plan.kv_label) || "auto KV"]);
        internals.push(["Draft Rounds", fmtTok(tot.drafts || 0), tot.mean_accept ? `${tot.mean_accept} tok/round` : "—"]);
      }
      $("engineInternalsGrid").innerHTML = internals.map(([k, v, s]) =>
        `<div class="stat-mini"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div><div class="s">${esc(s)}</div></div>`
      ).join("");

      // Per-Position Draft Acceptance Bars (groups long n-gram tails past P8 when > 12 positions)
      $("specRatePill").textContent = tot.drafted
        ? `${(tot.accept_pct || 0).toFixed(1)}%${meanAcc ? " · " + meanAcc.toFixed(2) + " tok/step" : ""}`
        : (liveAccPct > 0
          ? `Live ${liveAccPct.toFixed(1)}%${meanAcc ? " · " + meanAcc.toFixed(2) + " tok/step" : ""}`
          : "No drafts yet");
      const posBars = [];
      if (perPos.length <= 12) {
        for (let i = 0; i < perPos.length; i++) {
          const val = Math.max(0, Math.min(100, Number(perPos[i]) || 0));
          posBars.push({
            label: `P${i + 1}`,
            pct: val,
            pctText: val > 0 && val < 0.5 ? "<1%" : `${Math.round(val)}%`,
            grouped: false,
            title: `Position ${i + 1}: ${val.toFixed(1)}% accepted`,
          });
        }
        if ($("perPosNote")) $("perPosNote").textContent = "";
      } else {
        for (let i = 0; i < 8; i++) {
          const val = Math.max(0, Math.min(100, Number(perPos[i]) || 0));
          posBars.push({
            label: `P${i + 1}`,
            pct: val,
            pctText: val > 0 && val < 0.5 ? "<1%" : `${Math.round(val)}%`,
            grouped: false,
            title: `Position ${i + 1}: ${val.toFixed(1)}% accepted`,
          });
        }
        const ranges = [[8, 16], [16, 32], [32, 64], [64, perPos.length]];
        for (const [start, end] of ranges) {
          if (start >= perPos.length) break;
          const hi = Math.min(end, perPos.length);
          const vals = perPos.slice(start, hi).map((x) => Math.max(0, Math.min(100, Number(x) || 0)));
          if (!vals.length) continue;
          const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
          const mx = Math.max(...vals);
          const single = hi - start === 1;
          const label = single ? `P${start + 1}` : `P${start + 1}–${hi}`;
          posBars.push({
            label,
            pct: avg,
            pctText: avg > 0 && avg < 0.5 ? "<1%" : `${Math.round(avg)}%`,
            grouped: !single,
            title: single
              ? `Position ${start + 1}: ${avg.toFixed(1)}% accepted`
              : `${label} (${vals.length} pos): avg ${avg.toFixed(1)}% · max ${mx.toFixed(1)}%`,
          });
        }
        if ($("perPosNote")) $("perPosNote").textContent = `${perPos.length} pos · tail grouped`;
      }
      $("perPosBars").innerHTML = posBars.length
        ? posBars.map((b) => {
            const h = Math.max(4, Math.min(100, b.pct));
            return `<div class="pos-col${b.grouped ? " grouped" : ""}" title="${esc(b.title)}">
              <div class="pos-pct">${esc(b.pctText)}</div>
              <div class="pos-fill" style="height:${(h * 0.54).toFixed(0)}px"></div>
              <div class="pos-lbl">${esc(b.label)}</div>
            </div>`;
          }).join("")
        : `<div style="margin:auto;color:var(--dim);font-size:12px">Waiting for speculative draft position stats…</div>`;

      // 12-Cell Session Performance Breakdown
      const sessCells = [
        ["Requests", fmtTok(tot.requests || 0), finSummary || "no finished reqs"],
        ["Avg Decode", tot.avg_gen_tps != null ? `${tot.avg_gen_tps.toFixed(1)} t/s` : "—", `Last ${(tot.last_gen_tps || 0).toFixed(1)} t/s`],
        ["Peak Decode", tot.peak_gen_tps ? `${tot.peak_gen_tps.toFixed(1)} t/s` : "—", "Real request peak"],
        ["Avg Prefill", tot.avg_prompt_tps != null ? `${Math.round(tot.avg_prompt_tps).toLocaleString()} t/s` : "—", `Peak ${Math.round(tot.peak_prompt_tps || 0).toLocaleString()} t/s`],
        ["TTFT Avg", fmtSec(tot.ttft_avg_s), tot.ttft_p50_s != null ? `P50 ${fmtSec(tot.ttft_p50_s)} · P95 ${fmtSec(tot.ttft_p95_s)}` : "Time to first token"],
        ["E2E Latency", fmtSec(tot.e2e_avg_s), tot.e2e_p50_s != null ? `P50 ${fmtSec(tot.e2e_p50_s)} · P95 ${fmtSec(tot.e2e_p95_s)}` : "Full request wall time"],
        ["TPOT", tot.tpot_avg_ms != null ? `${tot.tpot_avg_ms.toFixed(2)} ms` : "—", "Inter-token latency"],
        ["Avg Req Size", tot.avg_prompt_tokens != null ? `${fmtTok(tot.avg_prompt_tokens)} → ${fmtTok(tot.avg_gen_tokens || 0)}` : "—", "Prompt → Output tok"],
        ["Prefix Cache", tot.prefix_hit_rate_pct != null ? `${tot.prefix_hit_rate_pct.toFixed(1)}%` : "—", tot.cache_saved_s ? `~${fmtSec(tot.cache_saved_s)} saved` : "Reused tokens"],
        ["New vs Cached", `${fmtTok(tot.new_prompt_tokens || 0)}`, `${fmtTok(tot.cached_tokens || 0)} cached`],
        ["Decode Busy", tot.decode_busy_s != null ? fmtSec(tot.decode_busy_s) : "—", tot.decode_gap_last_ms != null ? `Last gap ${tot.decode_gap_last_ms} ms` : `${tot.decode_gaps_over_bar || 0} stalls`],
        ["Spec / Preempt", meanAcc ? `${meanAcc.toFixed(2)} tok/step` : "—", `${tot.preemptions || 0} preemptions`],
      ];
      $("sessionStatsGrid").innerHTML = sessCells.map(([k, v, s]) =>
        `<div class="stat-mini"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div><div class="s">${esc(s)}</div></div>`
      ).join("");

      // Rich Recent Requests Table
      const reqs = m.requests || [];
      $("reqSummaryLine").textContent = `${tot.requests || reqs.length} total · showing last ${reqs.length}`;
      $("reqTableBody").innerHTML = reqs.length
        ? reqs.map((r) => {
            const pt = r.prompt_tokens || 0;
            const cached = r.cached_tokens || 0;
            const newPt = r.new_prompt_tokens != null ? r.new_prompt_tokens : Math.max(0, pt - cached);
            const cacheStr = r.cache_hit_pct != null ? `${r.cache_hit_pct.toFixed(1)}%` : "—";
            const specBits = [];
            if (r.accept_pct != null) specBits.push(`${r.accept_pct}%`);
            if (r.draft_len != null) specBits.push(`${r.draft_len}x`);
            return `<tr>
              <td class="mono">${esc(r.t || "")}</td>
              <td class="mono" style="color:var(--muted)">${esc(r.id || "—")} <span style="color:var(--dim)">s${r.slot != null ? r.slot : 0}</span></td>
              <td class="mono">${fmtTok(pt)} <span style="color:var(--dim);font-size:11px">(${fmtTok(newPt)}+${fmtTok(cached)})</span></td>
              <td class="mono" style="color:${(r.cache_hit_pct || 0) >= 50 ? "var(--good)" : "var(--muted)"}">${cacheStr}</td>
              <td class="mono">${r.ttft_s != null ? fmtSec(r.ttft_s) : "—"}</td>
              <td class="mono">${r.prompt_tps ? Math.round(r.prompt_tps).toLocaleString() + " t/s" : "—"}</td>
              <td class="mono">${fmtTok(r.gen_tokens || 0)}</td>
              <td class="mono" style="color:var(--data);font-weight:700">${r.gen_tps != null ? Number(r.gen_tps).toFixed(1) + " t/s" : "—"}</td>
              <td class="mono" style="color:var(--muted)">${r.tpot_ms != null ? r.tpot_ms.toFixed(1) + " ms" : "—"}</td>
              <td class="mono">${specBits.join(" · ") || "—"}</td>
              <td class="mono">${r.duration_s != null ? fmtSec(r.duration_s) : (r.ms ? fmtSec(r.ms / 1000) : "—")}</td>
              <td><span class="pill ${r.finish === "length" ? "warn" : "good"}" style="padding:1px 7px;font-size:10.5px">${esc(r.finish || "stop")}</span></td>
            </tr>`;
          }).join("")
        : '<tr><td colspan="12" style="color:var(--dim)">Waiting for completed inference requests…</td></tr>';

      // Agents list
      const agents = d.agents || [];
      $("agentsList").innerHTML = agents.map((a) => {
        let pillCls = "";
        let pillTxt = "Off";
        if (a.enabled) {
          if (a.sync_status === "ok") { pillCls = "good"; pillTxt = a.sync_detail ? `Synced` : "Synced"; }
          else if (a.sync_status === "error") { pillCls = "bad"; pillTxt = "Error"; }
          else if (a.sync_status === "missing") { pillCls = "warn"; pillTxt = "Not set up"; }
          else { pillCls = "accent"; pillTxt = "Opted In"; }
        }
        const subLine = a.enabled && a.sync_error
          ? `<div style="font-size:11px;color:var(--bad);margin-top:2px">${esc(a.sync_error)}</div>`
          : (a.enabled && a.sync_detail
              ? `<div style="font-size:11px;color:var(--good);margin-top:2px">${esc(a.sync_detail)}</div>`
              : "");
        return `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;padding:7px 10px;border-radius:8px;background:var(--panel2);border:1px solid var(--border)">
          <div style="min-width:0">
            <strong>${esc(a.label)}</strong>
            <div class="mono" style="font-size:11px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(a.path || a.note)}">${esc(a.path || a.note)}</div>
            ${subLine}
          </div>
          <span class="pill ${pillCls}" style="flex-shrink:0">${esc(pillTxt)}</span>
        </div>`;
      }).join("");

      // Log
      const lf = $("logFilter").value.trim().toLowerCase();
      const lines = (srv.log || []).filter((l) => !lf || l.toLowerCase().includes(lf));
      const logBox = $("logBox");
      const atBottom = logBox.scrollHeight - logBox.scrollTop - logBox.clientHeight < 30;
      logBox.textContent = lines.join("\n") || "(no engine log output yet)";
      if (atBottom) logBox.scrollTop = logBox.scrollHeight;
    }

    // Each gap starts a new path. Hardware-only ticks are never inference zeroes.
    function seriesPath(points, read, x, y) {
      let path = "", last = null;
      for (const p of points) {
        const value = read(p);
        if (!Number.isFinite(value)) { last = null; continue; }
        path += (last == null || p.t - last > TELEMETRY_GAP_SECONDS ? "M" : "L") + x(p.t).toFixed(1) + "," + y(value).toFixed(1);
        last = p.t;
      }
      return path;
    }

    function clockText(t) {
      return new Date(t * 1000).toLocaleTimeString([], {hour12: false});
    }

    const metrics = {
      gen: ["Decode", "tok/s", "data"], prompt: ["Prefill", "tok/s", "good"],
      kv: ["KV cache", "%", "sub"], waiting: ["Queued", "requests", "warn"],
      running: ["Running", "requests", "data"], draft_len: ["Draft", "tok/step", "sub"],
    };
    let chartPoints = [], cursorTime = null;
    const charts = [$("tpsChart"), $("gpuChart")];

    function renderCharts(d, powerLimit) {
      const m = d.metrics || {}, end = m.sampled_at;
      const pts = (m.history || []).filter(p => p.t >= end - state.chartWindow && p.t <= end + .1);
      chartPoints = pts;
      const key = state.chartMetric;
      const [name, unit, color] = metrics[key];
      const read = p => p.hardware_only ? null : p[key];
      const vals = pts.map(read).filter(Number.isFinite);
      const max = Math.max(0, ...vals);
      const active = vals.filter(v => v > 0);
      const ref = key === "gen" ? m.totals?.avg_gen_tps : key === "prompt" ? m.totals?.avg_prompt_tps : null;
      const maxY = key === "kv" ? 100 : Math.max(1, Math.ceil(Math.max(max, ref || 0) * 1.1));
      const mean = active.length ? (active.reduce((a,b) => a+b, 0) / active.length).toFixed(1) : "—";
      $("tpsChartLegend").textContent = vals.length
        ? `Peak ${max.toFixed(1)} ${unit}  ·  Active mean ${mean}  ·  ${vals.length} sample${vals.length === 1 ? "" : "s"}` +
          (ref ? `  ·  Session avg ${ref.toFixed(1)} (dashed)` : "")
        : "No samples for this metric in the selected window.";
      const start = pts.length > 1 ? pts[0].t : end - state.chartWindow;
      const span = Math.max(1, end - start);
      const host = state.hardwareChart === "host";
      const hasFlow = pts.some(p => Number.isFinite(p.flow_lph));
      const flow = state.hardwareChart === "flow";
      $("flowChartButton").classList.toggle("hidden", !hasFlow && !flow);
      const powerVals = pts.map(p => p.power).filter(Number.isFinite);
      const hasPower = powerVals.length > 0;
      const maxPower = hasPower ? Math.max(...powerVals) : 0;
      const powerScale = powerLimit || (hasPower ? Math.max(50, Math.ceil(maxPower / 50) * 50) : 0);
      const powerSeries = powerLimit
        ? ["Power", "%", "warn", p => p.power == null ? null : 100 * p.power / powerLimit,
            p => p.power == null ? null : `${(100 * p.power / powerLimit).toFixed(1)} % (${Math.round(p.power)} W)`]
        : hasPower
          ? ["Power", `W (/${powerScale} W)`, "warn", p => p.power == null ? null : 100 * p.power / powerScale,
              p => p.power == null ? null : `${p.power.toFixed(1)} W`]
          : ["Power", "W", "warn", () => null];
      const sensors = flow ? [
        ["Flow", "L/h", "sub", p => p.flow_lph],
      ] : host ? [
        ["CPU", "%", "data", p => p.cpu], ["RAM", "%", "sub", p => p.ram_pct],
      ] : [
        ["GPU", "%", "data", p => p.util], ["VRAM", "%", "sub", p => p.mem_pct],
        ["Temp", "°C", "bad", p => p.temp],
        powerSeries,
      ];
      if (!host && !flow && pts.some(p => Number.isFinite(p.coolant_temp))) {
        sensors.push(["Coolant", "°C", "good", p => p.coolant_temp]);
      }
      $("gpuLegend").innerHTML = sensors.map(([label, u, c]) =>
        `<span class="leg-item"><i class="leg-dot" style="background:var(--${c})"></i>${label} ${u}</span>`).join("") +
        (flow && !hasFlow ? "No flow samples" : !host && !flow && !powerLimit && !hasPower ? "Power unavailable" : "");

      function draw(box, limit, series, baseline) {
        if (box.clientWidth <= 0) return;
        const w = box.clientWidth, h = box.clientHeight, left = 46, width = w - left - 12;
        const x = t => left + Math.min(1, (t - start) / span) * width;
        const y = v => h - 26 - (h - 42) * Math.max(0, Math.min(1, v / limit));
        const precision = limit < 10 ? 1 : 0;
        const grid = [0,.5,1].map(f => `<path d="M${left} ${y(f*limit)}h${width}" stroke="var(--border)" stroke-dasharray="3 4"/>
          <text x="${left-7}" y="${y(f*limit)+4}" text-anchor="end">${(f*limit).toFixed(precision)}</text>
          <text x="${left+width*f}" y="${h-4}" text-anchor="${f===0?"start":f===1?"end":"middle"}">${clockText(start+span*f)}</text>`).join("");
        const paths = series.map(([, , c, fn]) => {
          const line = seriesPath(pts, fn, x, y);
          return line ? `<path d="${line}" fill="none" stroke="var(--${c})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>` : "";
        }).join("");
        const avg = baseline ? `<path d="M${left} ${y(baseline)}h${width}" stroke="var(--muted)" stroke-dasharray="6 5"/>` : "";
        box.innerHTML = `<svg aria-hidden="true">${grid}${avg}${paths}</svg><div class="cursor" hidden></div><output hidden></output>`;
        box.pointTime = px => start + (px-left) / width * span;
        box.showSample = p => {
          const mark = box.querySelector(".cursor"), tip = box.querySelector("output");
          mark.hidden = tip.hidden = !p;
          if (!p) return;
          mark.style.left = x(p.t) + "px";
          tip.style[x(p.t) > w/2 ? "left" : "right"] = "6px";
          tip.style[x(p.t) > w/2 ? "right" : "left"] = "auto";
          tip.textContent = clockText(p.t) + "  ·  " + series.map(([label,u,,fn,fmt]) => {
            if (fmt) {
              const text = fmt(p);
              return `${label} ${text ?? "—"}`;
            }
            const v = fn(p);
            return `${label} ${Number.isFinite(v) ? v.toFixed(1)+" "+u : "—"}`;
          }).join("  ·  ");
        };
      }
      draw(charts[0], maxY, [[name, unit, color, read]], ref);
      const flowMax = flow ? Math.max(10, Math.ceil(Math.max(0, ...pts.map(p => p.flow_lph ?? 0)) / 10) * 10) : 0;
      draw(charts[1], flow ? flowMax : 100, sensors);
      showCursor(cursorTime);
    }

    function showCursor(t) {
      const p = t == null ? null : chartPoints.reduce((a,b) => !a || Math.abs(b.t-t) < Math.abs(a.t-t) ? b : a, null);
      cursorTime = p?.t ?? null;
      charts.forEach(box => box.showSample?.(p));
    }
    for (const box of charts) {
      box.onpointermove = box.onpointerdown = e => showCursor(box.pointTime?.(e.clientX-box.getBoundingClientRect().left));
      box.onpointerleave = box.onblur = () => showCursor(null);
      box.onkeydown = e => {
        if (e.key === "Escape") showCursor(null);
        if (!["ArrowLeft","ArrowRight"].includes(e.key) || !chartPoints.length) return;
        e.preventDefault();
        const i = chartPoints.findIndex(p => p.t === cursorTime);
        const j = i < 0 ? chartPoints.length-1 : i + (e.key === "ArrowRight" ? 1 : -1);
        showCursor(chartPoints[Math.max(0, Math.min(chartPoints.length-1,j))].t);
      };
    }

    async function memoryAction(action, name) {
      try {
        if (action === "load") {
          const res = await api("/api/pool", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action, name }),
          });
          state.inspectModel = name;
          toast(res.message || `Loading ${name}…`, "good");
        } else {
          await api("/api/pool", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action, name }),
          });
          if (action === "unload") toast(`Parked ${name} in RAM`, "good");
          else if (action === "release") toast(`Freed RAM for ${name}`, "good");
          else if (action === "release_all") toast("Freed parked RAM", "good");
        }
        presetKey = "";
        await pollState();
      } catch (e) {
        toast(e.message, "bad");
      }
    }

    $("btnFreeAllRam").onclick = () => memoryAction("release_all");
    $("memoryRows").onclick = (e) => {
      const inspect = e.target.closest("[data-mem-inspect]");
      if (inspect) {
        state.inspectModel = inspect.dataset.memInspect;
        setView("telemetry");
        pollState();
        return;
      }
      const open = e.target.closest("[data-mem-open]");
      if (open) {
        $("clearFilters").click();
        state.selectedModel = open.dataset.memOpen;
        setView("studio");
        renderStudio();
        return;
      }
      const act = e.target.closest("[data-mem-action]");
      if (act) memoryAction(act.dataset.memAction, act.dataset.memId);
    };
    $("telemModelTabs").onclick = (e) => {
      const btn = e.target.closest("[data-telem-model]");
      if (!btn || state.frozen) return;
      state.inspectModel = btn.dataset.telemModel;
      pollState();
    };

    function updateMonitor() {
      if (state.view !== "telemetry" || !state.data) return;
      renderTelemetry(state.frozen || state.data);
    }
    new ResizeObserver(() => updateMonitor()).observe($("tpsChart"));
    $("freeze").onclick = () => {
      state.frozen = state.frozen ? null : state.data;
      $("freeze").textContent = state.frozen ? "Resume" : "Pause";
      $("freeze").setAttribute("aria-pressed", String(!!state.frozen));
      updateMonitor();
    };
    $("export").onclick = () => {
      if (!chartPoints.length) return toast("No data in this window.");
      const fields = ["gen","prompt","kv","kv_active","kv_cache","running","waiting","draft_len","util","mem_pct","mem_used","power","temp","cpu","ram_pct","coolant_temp","fan","fan_rpm","flow_lph"];
      const lines = ["time_utc,decode_tok_s,prefill_tok_s,kv_pct,kv_active_pct,kv_cache_pct,running,waiting,draft_len,gpu_pct,vram_pct,vram_mib,power_w,temp_c,cpu_pct,ram_pct,coolant_c,fan_pct,fan_rpm,flow_lph"];
      for (const p of chartPoints) {
        lines.push([new Date(p.t*1000).toISOString(), ...fields.map((k,i) =>
          (p.hardware_only && i < 8) || !Number.isFinite(p[k]) ? "" : p[k])].join(","));
      }
      const url = URL.createObjectURL(new Blob([lines.join("\r\n")], {type:"text/csv"}));
      const a = document.createElement("a");
      a.href = url;
      a.download = "ai-station-" + Math.floor(chartPoints.at(-1).t) + ".csv";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };

    // ---- Command Palette (Ctrl+K / ⌘K) ----
    const cmdDialog = $("cmdDialog");
    function buildCmdItems(q) {
      const term = (q || "").trim().toLowerCase();
      const d = state.data;
      const res = d?.residency || {};
      const st = d?.server?.state || "stopped";
      const running = st === "running" || st === "starting" || st === "sleeping" || (res.loaded?.length > 0);
      const groups = [];

      const actions = [
        { label: "GPU presets", sub: "Open Overview", run: () => setView("home") },
        { label: running ? (res.enabled ? "Park loaded model(s) in RAM" : "Stop active model") : "Start active model", sub: d?.active_model?.short || "", run: () => (running ? $("btnStop").click() : $("btnStart").click()) },
        ...(res.ram_used_bytes > 0 ? [{ label: "Free parked RAM", sub: `${fmtGiB(res.ram_used_bytes)} currently parked`, run: () => memoryAction("release_all") }] : []),
        { label: "Switch to Models", sub: "Browse & load models", run: () => setView("studio") },
        { label: "Switch to Telemetry", sub: "Live metrics & charts", run: () => setView("telemetry") },
        { label: "Open Settings", sub: "Engine, memory, storage, API & agents", run: () => openSettings("tuning") },
        { label: "Add local GGUF or scan folder", sub: "Open local library bar", run: () => { setView("studio"); $("localDrawer").classList.remove("hidden"); $("localPathInput").focus(); } },
        { label: "Rescan local GGUF folders", sub: "Refresh local library", run: () => $("btnRescan").click() },
        { label: "Reset session statistics", sub: "Clear telemetry counters", run: () => $("btnResetStats").click() },
        { label: "Toggle light / dark theme", sub: "Switch interface theme", run: () => $("btnTheme").click() },
      ];
      if (d?.recommendation?.model_id) {
        actions.unshift({
          label: `Load recommended: ${d.recommendation.model_short || d.recommendation.model_id}`,
          sub: d.recommendation.model_title || "",
          run: () => $("btnLoadIdeal").click(),
        });
      }
      const matchActions = actions.filter((a) => !term || `${a.label} ${a.sub}`.toLowerCase().includes(term));
      if (matchActions.length) groups.push({ title: "Actions", items: matchActions });

      const gpus = d?.all_gpus || [];
      if (gpus.length > 1) {
        const nameCounts = new Map();
        for (const g of gpus) {
          const label = g.short_name || g.name || "";
          nameCounts.set(label, (nameCounts.get(label) || 0) + 1);
        }
        const gpuActs = [
          { label: "GPU: Auto (Best)", sub: "Let AI Station choose", run: () => switchGpu("") },
          ...gpus.map((g) => {
            const label = g.short_name || g.name || "";
            const dup = (nameCounts.get(label) || 0) > 1;
            const idxStr = String(g.index);
            return {
              label: dup ? `GPU ${idxStr}: ${label}` : `GPU: ${label}`,
              sub: `${Math.round((g.mem_total || 0) / 1024)} GiB${g.selected ? " · active" : ""}`,
              run: () => switchGpu(idxStr),
            };
          }),
        ].filter((a) => !term || `${a.label} ${a.sub}`.toLowerCase().includes(term));
        if (gpuActs.length) groups.push({ title: "GPUs", items: gpuActs });
      }

      const models = state.catalog
        .filter((m) => !term || `${m.id} ${m.title} ${m.family_label} ${m.category_label} ${m.quant_badge}`.toLowerCase().includes(term))
        .slice(0, 16)
        .map((m) => ({
          label: m.title,
          sub: `${m.family_label} · ${m.vram_gib} GiB · ${fmtCtx(m.context_fit_gpu)} · ${m.ready ? "Ready" : (m.fits_gpu ? `${m.missing_gb} GB` : "Too large")}`,
          run: () => {
            $("clearFilters").click();
            state.selectedModel = m.id;
            setView("studio");
            renderStudio();
            renderFamilyStrip();
          },
        }));
      if (models.length) groups.push({ title: "Models", items: models });
      return groups;
    }

    function renderCmdList() {
      const groups = buildCmdItems($("cmdInput").value);
      const flat = [];
      let html = "";
      const count = groups.reduce((n, g) => n + g.items.length, 0);
      state.cmdIndex = Math.min(state.cmdIndex, Math.max(0, count - 1));
      for (const g of groups) {
        html += `<div class="cmd-group-lbl">${esc(g.title)}</div>`;
        for (const item of g.items) {
          const idx = flat.length;
          flat.push(item);
          html += `<button type="button" class="cmd-item${idx === state.cmdIndex ? " active" : ""}" role="option" id="cmdOption${idx}" aria-selected="${idx === state.cmdIndex}" data-cidx="${idx}">
            <span>${esc(item.label)}</span>
            <span class="cmd-item-sub">${esc(item.sub)}</span>
          </button>`;
        }
      }
      state.cmdItems = flat;
      if (state.cmdIndex >= flat.length) state.cmdIndex = Math.max(0, flat.length - 1);
      if (flat.length) $("cmdInput").setAttribute("aria-activedescendant", `cmdOption${state.cmdIndex}`);
      else $("cmdInput").removeAttribute("aria-activedescendant");
      $("cmdList").innerHTML = html || `<div style="padding:18px;text-align:center;color:var(--muted);font-size:13px">No matching models or actions.</div>`;
      $("cmdList").querySelectorAll("[data-cidx]").forEach((btn) => {
        btn.onclick = () => runCmdItem(Number(btn.dataset.cidx));
      });
    }

    function runCmdItem(idx) {
      const item = state.cmdItems[idx];
      if (!item) return;
      cmdDialog.close();
      item.run();
    }

    function openCmdPalette() {
      $("cmdInput").value = "";
      state.cmdIndex = 0;
      renderCmdList();
      if (!cmdDialog.open) cmdDialog.showModal();
      $("cmdInput").focus();
    }

    $("statusPill").onclick = openCmdPalette;
    $("cmdInput").oninput = () => { state.cmdIndex = 0; renderCmdList(); };
    $("cmdInput").onkeydown = (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (state.cmdItems.length) state.cmdIndex = (state.cmdIndex + 1) % state.cmdItems.length;
        renderCmdList();
        $("cmdList").querySelector(".cmd-item.active")?.scrollIntoView({ block: "nearest" });
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (state.cmdItems.length) state.cmdIndex = (state.cmdIndex - 1 + state.cmdItems.length) % state.cmdItems.length;
        renderCmdList();
        $("cmdList").querySelector(".cmd-item.active")?.scrollIntoView({ block: "nearest" });
      } else if (e.key === "Enter") {
        e.preventDefault();
        runCmdItem(state.cmdIndex);
      }
    };
    cmdDialog.addEventListener("click", (e) => { if (e.target === cmdDialog) cmdDialog.close(); });

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        if (settingsModal.open) return;
        e.preventDefault();
        if (cmdDialog.open) cmdDialog.close();
        else openCmdPalette();
      }
    });

    // ---- Topbar & Studio Event Wiring ----
    async function switchGpu(match) {
      try {
        await api("/api/gpu", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ match }),
        });
        toast("Switched active GPU & updated recommendation", "good");
        $("gpuSelect").dataset.key = "";
        await pollState();
        await refreshCatalog(true);
      } catch (err) {
        toast("GPU switch failed: " + err.message, "bad");
        $("gpuSelect").dataset.key = "";
        if (state.data) renderTopbar(state.data);
      }
    }
    $("gpuSelect").onchange = (e) => switchGpu(e.target.value);

    $("btnStart").onclick = async () => {
      try {
        const res = await api("/api/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ auto_download: true }),
        });
        toast(res.message || "Starting model…", "good");
        setView("telemetry");
        pollState();
      } catch (e) { toast("Start failed: " + e.message, "bad"); }
    };

    $("btnStop").onclick = async () => {
      try {
        const res = await api("/api/stop", { method: "POST" });
        toast(res.message || "Model parked");
        pollState();
      } catch (e) { toast("Park failed: " + e.message, "bad"); }
    };

    $("btnVramGuardRestart").onclick = async () => {
      const btn = $("btnVramGuardRestart");
      btn.disabled = true;
      try {
        const res = await api("/api/restart", { method: "POST" });
        toast(res.message || "Restarting with safer VRAM reserve…", "good");
        pollState();
      } catch (e) {
        toast("Restart failed: " + e.message, "bad");
      } finally {
        btn.disabled = false;
      }
    };

    $("btnLoadIdeal").onclick = async () => {
      if (!state.data || !state.data.recommendation) return;
      const rec = state.data.recommendation;
      const mid = rec.model_id;
      if (modelResidency(state.data, mid).running) {
        inspectRunningModel(mid);
        return;
      }
      const matchingPreset = (state.data.qwen4_profiles || []).find((p) => p.id === rec.recommended_preset && p.model_id === mid);
      if (matchingPreset) {
        await applyQwen4Preset(matchingPreset.id, $("btnLoadIdeal"));
        return;
      }
      try {
        const res = await api("/api/switch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: mid, auto_download: true }),
        });
        state.selectedModel = mid;
        state.inspectModel = mid;
        toast(res.message || `Loading recommended model (${mid})…`, "good");
        setView("telemetry");
        pollState();
      } catch (e) { toast("Error: " + e.message, "bad"); }
    };

    $("btnInspectIdeal").onclick = () => {
      if (!state.data || !state.data.recommendation) return;
      $("clearFilters").click();
      state.selectedModel = state.data.recommendation.model_id;
      renderStudio();
      renderFamilyStrip();
      $("detailPane").scrollIntoView({ behavior: "smooth", block: "nearest" });
    };

    $("btnCancelSetup").onclick = async () => {
      await api("/api/setup/cancel", { method: "POST" });
      toast("Cancelling download…");
    };

    $("btnQuit").onclick = async () => {
      if (!confirm("Stop AI Station and exit?")) return;
      try { await api("/api/quit", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ keep_model: false }) }); } catch (_) {}
      window.close();
    };

    $("profileFamilyTabs").querySelectorAll("[data-profile-tab]").forEach((btn) => {
      btn.onclick = () => {
        state.profileTab = btn.dataset.profileTab;
        if (state.data) renderQwen4Profiles(state.data);
      };
    });

    $("familyChips").querySelectorAll(".fam-tab").forEach((c) => {
      c.onclick = () => {
        state.famFilter = c.dataset.fam;
        $("familyChips").querySelectorAll(".fam-tab").forEach((x) => x.classList.toggle("active", x === c));
        if (["qwen4", "mistral5", "muse", "glm5", "inkling"].includes(c.dataset.fam)) {
          state.profileTab = c.dataset.fam;
          if (state.data) renderQwen4Profiles(state.data);
        }
        renderStudio();
      };
    });
    $("catSelect").onchange = (e) => { state.catFilter = e.target.value; renderStudio(); };
    $("toggleFits").onclick = () => {
      state.onlyFits = !state.onlyFits;
      $("toggleFits").setAttribute("aria-pressed", String(state.onlyFits));
      renderStudio();
    };
    $("toggleReady").onclick = () => {
      state.onlyReady = !state.onlyReady;
      $("toggleReady").setAttribute("aria-pressed", String(state.onlyReady));
      renderStudio();
    };
    $("searchInput").oninput = (e) => { state.search = e.target.value; renderStudio(); };

    $("clearFilters").onclick = () => {
      state.search = $("searchInput").value = "";
      state.catFilter = $("catSelect").value = "all";
      state.onlyFits = state.onlyReady = false;
      $("toggleFits").setAttribute("aria-pressed", "false");
      $("toggleReady").setAttribute("aria-pressed", "false");
      $("familyChips").querySelector("[data-fam=all]").click();
    };

    // Inline local GGUF drawer
    $("btnToggleLocal").onclick = () => {
      const box = $("localDrawer");
      const opening = box.classList.contains("hidden");
      box.classList.toggle("hidden");
      if (opening) $("localPathInput").focus();
    };
    $("btnCloseLocal").onclick = () => $("localDrawer").classList.add("hidden");

    async function addLocalPath() {
      const path = $("localPathInput").value.trim();
      if (!path) { toast("Enter a .gguf file or folder path first", "bad"); return; }
      try {
        const r = await api("/api/library/add", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path }),
        });
        $("localPathInput").value = "";
        toast(`Added ${r.kind}: ${r.models_count} local models indexed`, "good");
        refreshCatalog(true);
      } catch (e) { toast("Error: " + e.message, "bad"); }
    }
    $("btnAddLocal").onclick = addLocalPath;
    $("localPathInput").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); addLocalPath(); } };

    $("btnRescan").onclick = async () => {
      const r = await api("/api/library/scan", { method: "POST" });
      toast(`Scanned local library: ${r.models_count} GGUF models found`, "good");
      refreshCatalog(true);
    };

    // Telemetry controls
    for (const [id, attr, key] of [["windowChips","win","chartWindow"],["metricChips","metric","chartMetric"],["hardwareChips","hardware","hardwareChart"]]) {
      const chips = $(id).querySelectorAll(".chip");
      for (const chip of chips) {
        chip.setAttribute("aria-pressed", String(chip.classList.contains("active")));
        chip.onclick = () => {
          state[key] = attr === "win" ? Number(chip.dataset.win) : chip.dataset[attr];
          chips.forEach(x => {
            x.classList.toggle("active", x === chip);
            x.setAttribute("aria-pressed", String(x === chip));
          });
          updateMonitor();
        };
      }
    }
    const panels = document.querySelectorAll("[data-panel]");
    function showMonitorPanels(selected) {
      panels.forEach(btn => {
        const active = btn.dataset.panel === selected;
        $(btn.dataset.panel).classList.toggle("hidden", !active);
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-pressed", String(active));
      });
    }
    panels.forEach(btn => btn.onclick = () => {
      showMonitorPanels(btn.dataset.panel);
      updateMonitor();
    });
    $("logFilter").oninput = updateMonitor;
    $("btnResetStats").onclick = async () => {
      try {
        const name = state.data?.telemetry_model_id || "";
        await api("/api/metrics/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(name ? { name } : {}) });
        if (state.frozen) $("freeze").click();
        toast("Session statistics reset");
        pollState();
      } catch (e) { toast("Reset failed: " + e.message, "bad"); }
    };

    const profileFields = ["routeFirst","routeSecond","routeThird"].map($);
    let routeData;
    function describeChoices() {
      const chosen = profileFields.map(field => routeData?.models.find(m => m.id === field.value)).filter(Boolean);
      $("routeCapabilities").textContent = chosen.map(m =>
        m.id + " · " + fmtCtx(m.context) + " · " +
        (m.live ? ($("profileAlias").value === "station/subagent" ? m.free_helper_slots + " helper slot(s) free"
          : m.free_slots + "/" + m.slots + " slots free") : m.slots + " slot(s)") + " · " +
        (m.vision ? "Vision" : "Text") + (m.reasoning ? " · Reasoning" : "") +
        (m.tools == null ? " · Tools untested" : m.tools ? " · Tool check passed" : " · Tool check failed")
      ).join(" / ") || "Automatic ranking uses benchmark results, available slots and GPU load.";
    }
    function gpuHint() {
      const field = $("profileGpu");
      const hint = $("profileGpuHint");
      if (field.value === "auto") {
        const home = routeData.auto_placements?.[$("profileAlias").value];
        const detail = $("profileAlias").value === "station/subagent"
          ? "Helpers prefer free slots on compatible running models and can use a smaller model when VRAM is tight."
          : "Auto reuses running models and can switch GPUs for capacity, load or compatibility.";
        hint.textContent = home ? home.reason + ". " + detail : "Automatic GPU selection";
      } else {
        hint.textContent = (routeData.gpus || []).some(g => g.id === field.value)
          ? "Only this GPU will be used, including for fallback models. Requests can fail if it cannot run the model."
          : "Pinned GPU unavailable. Choose Auto or another GPU to resume routing.";
      }
    }
    function editRoute() {
      if (!routeData) return;
      const p = routeData.profiles[$("profileAlias").value];
      if (!p) return;
      const gpus = routeData.gpus || [];
      const home = routeData.auto_placements?.[$("profileAlias").value];
      const gpu = $("profileGpu");
      const gpuName = g => "GPU " + g.index + " · " + g.name +
        (g.display_active ? " · Desktop (+" + g.desktop_reserve_mib + " MiB reserve)" : "");
      const recommended = gpus.find(g => g.index === home?.target);
      gpu.replaceChildren(new Option(recommended ? "Auto · " + gpuName(recommended) : "Auto", "auto"));
      for (const g of gpus) {
        const memory = g.total_mib ? " · " + (g.total_mib / 1024).toFixed(1) + " GiB" : "";
        gpu.add(new Option(gpuName(g) + memory, g.id));
      }
      if (p.gpu && !gpus.some(g => g.id === p.gpu)) gpu.add(new Option("Unavailable GPU", p.gpu));
      gpu.value = p.gpu || "auto";
      gpu.onchange = gpuHint;
      gpuHint();
      $("profilePriority").value = p.priority;
      $("allowOther").value = p.fallback ? "yes" : "no";
      for (const [i, field] of profileFields.entries()) {
        field.replaceChildren(new Option("Automatic", ""));
        for (const m of routeData.models) field.add(new Option(m.id, m.id));
        const value = p.models[i] || "";
        if (value && !routeData.models.some(m => m.id === value)) field.add(new Option(value + " (unavailable)", value));
        field.value = value;
        field.onchange = describeChoices;
      }
      describeChoices();
      $("routeStatus").textContent = routeData.automatic ? "Changes apply immediately when saved." : "Automatic pool required.";
    }
    let routesSeq = 0;
    async function refreshRoutes(action) {
      const seq = ++routesSeq;
      const alias = $("profileAlias").value;
      const payload = action === "reset" ? {} : {
        models:profileFields.map(field => field.value).filter(Boolean),
        priority:$("profilePriority").value, fallback:$("allowOther").value === "yes",
        gpu:$("profileGpu").value || "auto"
      };
      $("saveRoute").disabled = $("resetRoute").disabled = $("profileAlias").disabled = true;
      try {
        const res = await api("/api/routing", action ? {method:"POST",
          headers:{"Content-Type":"application/json"}, body:JSON.stringify({alias,profile:payload})} : undefined);
        if (!settingsModal.open || seq !== routesSeq) return;
        routeData = res;
        $("profileAlias").replaceChildren(...Object.keys(routeData.profiles).map(id => new Option(id,id)));
        if (alias && Object.prototype.hasOwnProperty.call(routeData.profiles, alias)) $("profileAlias").value = alias;
        editRoute();
        if (action) $("routeStatus").textContent = "Profile saved.";
      } catch (e) {
        if (!settingsModal.open || seq !== routesSeq) return;
        $("routeStatus").textContent = e.message;
      } finally {
        if (seq === routesSeq || !settingsModal.open) {
          $("profileAlias").disabled = false;
          $("saveRoute").disabled = $("resetRoute").disabled = !routeData?.automatic;
        }
      }
    }
    $("profileAlias").onchange = editRoute;
    $("saveRoute").onclick = () => refreshRoutes("save");
    $("resetRoute").onclick = () => refreshRoutes("reset");

    let routingTimer;
    async function refreshDecisions() {
      clearTimeout(routingTimer);
      if (state.view !== "telemetry" || !$("routingPanel").open) return;
      try {
        const d = await api("/api/routing");
        $("routingQueue").textContent = d.queue.length ? d.queue.map(q =>
          q.model + " · " + ["Background","Normal","High"][q.priority] + " · " + q.seconds + " s").join(" / ")
          : "No requests waiting";
        const box = $("routingLog");
        const latest = String(d.decisions[0]?.time);
        if (box.dataset.latest !== latest) {
          box.dataset.latest = latest;
          box.innerHTML = d.decisions.map(r => {
            const gpu = r.gpus.length ? " · GPU " + r.gpus.join("+") : "";
            const placement = r.placement;
            const requested = placement ? (placement.mode === "manual" ? "Pinned" : "Auto") +
              (placement.target == null ? " · unavailable" : " · target GPU " + placement.target) +
              " · " + esc(placement.reason) : "";
            const items = r.candidates.map(c =>
              "<li>" + esc(c.model) + " · GPU " + c.gpu + " · cost " + c.cost + " · " + esc(c.reasons.join(", ")) + "</li>").join("");
            return "<details><summary>" + new Date(r.time*1000).toLocaleTimeString() + " · " + esc(r.alias) +
              " → " + esc(r.selected || "—") + gpu + " · " + esc(r.outcome) + "</summary><p>" +
              esc(r.workload) + " · " + esc(r.priority) + " · ~" + r.context + " tokens · attempt " + (r.attempt || "—") +
              "</p><p>" + requested + "</p><ol>" + items + "</ol></details>";
          }).join("") || "No virtual requests yet.";
        }
      } catch(e) { $("routingQueue").textContent = e.message; }
      clearTimeout(routingTimer);
      routingTimer = setTimeout(refreshDecisions, 2500);
    }
    $("routingPanel").ontoggle = refreshDecisions;

    async function copyText(value, success) {
      try {
        if (!navigator.clipboard?.writeText) throw new Error("Clipboard unavailable");
        await navigator.clipboard.writeText(value);
        if (settingsModal.open) $("settingsError").textContent = success;
        else toast(success, "good");
      } catch {
        const message = "Clipboard unavailable. Copy the value manually.";
        if (settingsModal.open) $("settingsError").textContent = message;
        else toast(message, "bad");
      }
    }
    for (const id of ["auto","fast","coding","reasoning","subagent","vision"]) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn sm";
      btn.textContent = "station/" + id;
      btn.onclick = () => copyText(btn.textContent, "Copied " + btn.textContent);
      $("routeIds").append(btn);
    }
    $("btnCopyApi").onclick = () => {
      if (state.data) copyText(state.data.api_url, "Copied API URL: " + state.data.api_url);
    };
    $("btnCopyCurl").onclick = () => {
      if (!state.data) return;
      const model = state.data.telemetry_model_id || state.data.active_model_id || state.data.active_model?.api_model_id || "ai-station";
      const url = state.data.api_url;
      const snippet = `curl ${url}/chat/completions -H "Content-Type: application/json" -d '${JSON.stringify({model,messages:[{role:"user",content:"Hello!"}]}).replaceAll("'","'\\''")}'`;
      copyText(snippet, "Copied curl snippet");
    };
    $("btnCopyLog").onclick = () => {
      const txt = ($("logBox") && $("logBox").textContent) || "";
      if (!txt.trim()) { toast("Log is empty"); return; }
      copyText(txt, "Copied engine log to clipboard");
    };

    function readA4x2(envStr) {
      const parts = String(envStr || "").trim().split(/\s+/).filter(Boolean);
      for (let i = parts.length - 1; i >= 0; i--) {
        const m = parts[i].match(/^Q27_ACT_A4X2=(.*)$/);
        if (m) {
          const val = m[1].trim().toLowerCase();
          if (val === "all" || val === "off" || val === "decode") return val;
        }
      }
      return "decode";
    }

    function writeA4x2(envStr, mode) {
      const kept = String(envStr || "").trim().split(/\s+/).filter((p) => p && !p.startsWith("Q27_ACT_A4X2="));
      if (mode && mode !== "decode") kept.push(`Q27_ACT_A4X2=${mode}`);
      return kept.join(" ");
    }

    function updateLanHelper() {
      const box = $("lanHelperBox");
      if (!box) return;
      const host = ($("s_api_host").value || "127.0.0.1").trim();
      const port = Number($("s_api_port").value) || 8003;
      const shared = host && host !== "127.0.0.1";
      box.classList.toggle("hidden", !shared);
      if (!shared) return;
      const addrs = (state.data && state.data.settings && state.data.settings.choices && state.data.settings.choices.local_addresses) || [];
      const firstIp = (addrs[0] && addrs[0].address) || "";
      const displayHost = host === "0.0.0.0" ? (firstIp || "<this-pc-ip>") : host;
      $("lanUrlPreview").value = `http://${displayHost}:${port}/v1`;
      const scriptPath = (state.data && state.data.lan_script) || "";
      $("btnCopyFirewall").classList.toggle("hidden", !scriptPath);
      $("lanFirewallHint").classList.toggle("hidden", !scriptPath);
    }

    // ---- Context-Aware Settings Dialog ----
    const settingsModal = $("settingsModal");
    const FAMILY_LABELS = { qwen4: "Qwen4 · Basalt / Strata", mistral5: "Mistral 5 Nano", muse: "Muse Glimmer 1.5", glm5: "GLM-5", qwen38: "Qwen3.8 (q27)", gemma4: "Gemma 4", inkling: "Inkling 2" };

    function syncMuseMirrors() {
      const drafting = $("s_strata_drafting").value;
      $("s_glimmer_drafting").value = drafting === "mtp" ? "auto" : drafting;
      const bkv = $("s_basalt_kv");
      const mkv = $("s_muse_basalt_kv");
      if (bkv && mkv) {
        mkv.value = ["auto", "nvfp4", "int8", "fp8", "fp16"].includes(bkv.value) ? bkv.value : "auto";
      }
      const m5kv = $("s_mistral5_basalt_kv");
      if (bkv && m5kv) {
        m5kv.value = ["auto", "int8", "fp8"].includes(bkv.value) ? bkv.value : (bkv.value === "fp16" ? "int8" : "fp8");
      }
      const reff = $("s_reasoning_effort");
      const mreff = $("s_muse_reasoning_effort");
      if (reff && mreff) {
        const mapped = reff.value === "max" ? "xhigh" : (reff.value === "minimal" ? "low" : reff.value);
        mreff.value = ["none", "low", "medium", "high", "xhigh"].includes(mapped) ? mapped : "high";
      }
      const m5reff = $("s_mistral5_reasoning_effort");
      if (reff && m5reff) {
        const mapped5 = (reff.value === "none" || reff.value === "minimal" || reff.value === "low")
          ? "low"
          : ((reff.value === "xhigh" || reff.value === "max") ? "max" : "high");
        m5reff.value = mapped5;
      }
    }

    function arrangeFamilySettings(family) {
      const activeSlot = $("activeFamilySlot");
      const otherSlot = $("otherFamiliesSlot");
      const allGroups = [...document.querySelectorAll("[data-fam-group]")];
      const otherNames = [];
      for (const el of allGroups) {
        const fam = el.dataset.famGroup;
        if (fam === family) {
          activeSlot.appendChild(el);
        } else {
          otherSlot.appendChild(el);
          otherNames.push(FAMILY_LABELS[fam] || fam);
        }
      }
      activeSlot.classList.toggle("hidden", !activeSlot.children.length);
      $("otherFamiliesSummary").textContent = otherNames.length
        ? `Other model families (${otherNames.join(", ")})`
        : "Model family options";
    }

    function syncQuickPills() {
      const ctxVal = String(Number($("s_context_size").value) || 0);
      $("ctxQuickPills").querySelectorAll("[data-ctx]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.ctx === ctxVal));
      });
      const slotVal = String(Number($("s_slots").value) || 1);
      $("slotQuickPills").querySelectorAll("[data-slot]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.slot === slotVal));
      });
      const atVal = $("s_autotune_mode").value || "balanced";
      $("autotunePills").querySelectorAll("[data-at]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.at === atVal));
      });
    }

    function applyPatchToForm(patch) {
      if (!patch || typeof patch !== "object") return;
      for (const [k, val] of Object.entries(patch)) {
        const el = $("s_" + k);
        if (!el) continue;
        if (el.type === "checkbox") {
          el.checked = Boolean(val);
        } else {
          if (k === "strata_vram_reserve_mib" && el.tagName === "SELECT" && ![...el.options].some((o) => o.value === String(val))) {
            el.insertAdjacentHTML("beforeend", `<option value="${esc(String(val))}">${esc(String(val))} MiB</option>`);
          }
          if (k === "basalt_conversation_cache_gib" && el.tagName === "SELECT" && ![...el.options].some((o) => o.value === String(val))) {
            el.insertAdjacentHTML("beforeend", `<option value="${esc(String(val))}">${esc(String(val))} GiB RAM</option>`);
          }
          el.value = String(val);
        }
      }
      syncQuickPills();
      syncMuseMirrors();
    }

    // A reply belongs to the exact dialog, mode and edits that requested it.
    let settingsRevision = 0, settingsBaseline = {};
    function settingsEdited() { settingsRevision++; }
    settingsModal.addEventListener("input", settingsEdited, true);
    settingsModal.addEventListener("change", settingsEdited, true);

    async function refreshAutotunePreview(applyToForm = false) {
      const revision = ++settingsRevision;
      $("autotuneReasons").replaceChildren();
      try {
        const mode = $("s_autotune_mode").value || "balanced";
        const res = await api("/api/autotune", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: state.settingsModelId || undefined, mode, apply: false }),
        });
        if (!settingsModal.open || revision !== settingsRevision) return;
        if (res.machine) {
          const m = res.machine;
          const desk = m.desktop_vram_gib > 0 ? ` · ${m.desktop_vram_gib.toFixed(1)}G desktop` : "";
          $("autotuneMachineBadge").textContent = `${m.gpu} · ${m.vram_free_gib.toFixed(1)}/${m.vram_total_gib.toFixed(0)}G free${desk} · ${Math.round(m.ram_total_gib)}G RAM`;
        }
        $("autotuneReasons").innerHTML = (res.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
        if (applyToForm && res.patch) {
          applyPatchToForm(res.patch);
          toast(`Auto-Tuned (${res.mode_label}) for ${res.machine ? res.machine.gpu : "this PC"} — click Save to apply`, "good");
          updateSettingsPlanPreview();
        }
      } catch (e) {
        if (!settingsModal.open || revision !== settingsRevision) return;
        if (applyToForm) {
          $("autotuneReasons").innerHTML = `<li style="color:var(--bad)">${esc("Auto-tune failed: " + e.message)}</li>`;
          toast("Auto-tune failed: " + e.message, "bad");
        } else {
          $("autotuneReasons").innerHTML = "";
        }
      }
    }

    function getModelEffectiveSettings(modelId) {
      const s = state.data && state.data.settings;
      if (!s) return {};
      const base = Object.assign({}, s.values || {});
      const defs = s.defaults || {};
      const pmKeys = s.per_model_keys || Object.keys(defs);
      const targetId = modelId || (state.data && state.data.active_model_id) || "";
      const overrides = (s.model_settings && targetId && s.model_settings[targetId]) || null;
      for (const k of pmKeys) {
        if (defs[k] !== undefined) base[k] = defs[k];
      }
      if (overrides) {
        Object.assign(base, overrides);
      } else if (targetId && targetId === (state.data && state.data.active_model_id)) {
        for (const k of pmKeys) {
          if (s.values && s.values[k] !== undefined) base[k] = s.values[k];
        }
      }
      return base;
    }

    function openSettings(tab = "tuning", focusModelId = "") {
      if (!state.data || !state.data.settings) return;
      clearTimeout(state.planTimer);
      state.planTimer = null;
      if (planAbort) { planAbort.abort(); planAbort = null; }
      routesSeq++;
      settingsRevision++;
      const targetId = focusModelId || state.data.active_model_id || "";
      state.settingsModelId = targetId;
      const targetModel = state.catalog.find((m) => m.id === targetId) || state.data.active_model || {};
      const modelShort = targetModel.short || targetId || "Default";
      const v = getModelEffectiveSettings(targetId);
      const ch = state.data.settings.choices;
      $("s_kv_cache").innerHTML = (ch.kv_cache || []).map((k) => `<option value="${esc(k)}">${esc(k)}</option>`).join("");

      for (const id of [
        "backend", "autotune_mode", "context_size", "kv_cache", "slots", "subagent_context", "idle_unload_minutes", "pool_ram_gib", "pool_reserve_mib", "ram_cache_gib",
        "glimmer_kv", "strata_kv", "strata_ple", "strata_ple_io", "strata_loop", "strata_drafting", "strata_vram_reserve_mib",
        "basalt_memory", "basalt_loop", "basalt_kv", "basalt_drafter", "basalt_conversation_cache_gib", "basalt_route_tail_skip", "basalt_route_prior", "qwen4_profile", "q27_spec", "q27_kv",
        "tuning_profile", "reasoning_mode", "chat_template_mode", "reasoning_effort", "draft_tokens", "draft_sampling",
        "storage_dir", "models_dir", "api_host", "api_port", "station_port", "api_key", "close_action",
        "llama_server_bin", "extra_args", "extra_env",
      ]) {
        const el = $("s_" + id);
        if (!el || v[id] === undefined) continue;
        // A value set in the JSON config that the list does not offer gets its own entry, so saving keeps it.
        if (id === "basalt_conversation_cache_gib" && ![...el.options].some((o) => o.value === String(v[id]))) {
          el.insertAdjacentHTML("beforeend", `<option value="${esc(String(v[id]))}">${esc(String(v[id]))} GiB RAM</option>`);
        }
        if (id === "strata_vram_reserve_mib" && ![...el.options].some((o) => o.value === String(v[id]))) {
          el.insertAdjacentHTML("beforeend", `<option value="${esc(String(v[id]))}">${esc(String(v[id]))} MiB</option>`);
        }
        if (id === "subagent_context" && ![...el.options].some((o) => o.value === String(v[id]))) {
          el.insertAdjacentHTML("beforeend", `<option value="${esc(String(v[id]))}">${esc(fmtCtx(v[id]))} tokens</option>`);
        }
        el.value = v[id];
      }
      for (const id of ["spec_enabled", "vision", "main_first", "fit_context", "second_gpu", "lan", "autostart", "check_updates"]) {
        const el = $("s_" + id);
        if (el) el.checked = Boolean(v[id]);
      }
      // Empty in the settings file means the channel follows the installed version.
      $("s_update_channel").value = v.update_channel || state.data.update?.channel || "stable";
      syncChannelHelp();
      $("s_q27_precision").value = readA4x2(v.extra_env);
      const pick = $("s_api_host_pick");
      if (pick) {
        const addrs = ch.local_addresses || (ch.local_ips || []).map((ip) => ({ address: ip, name: "" }));
        const opts = [
          `<option value="127.0.0.1">This PC only (127.0.0.1)</option>`,
          `<option value="0.0.0.0">All interfaces / LAN (0.0.0.0)</option>`,
          ...addrs.map((row) => `<option value="${esc(row.address)}">${esc(row.address)}${row.name ? ` (${esc(row.name)})` : ""}</option>`),
        ];
        pick.innerHTML = opts.join("");
        const curHost = String(v.api_host || "127.0.0.1");
        if (![...pick.options].some((o) => o.value === curHost)) {
          pick.insertAdjacentHTML("beforeend", `<option value="${esc(curHost)}">Custom (${esc(curHost)})</option>`);
        }
        pick.value = curHost;
      }
      updateLanHelper();
      $("s_scan_dirs").value = (v.scan_dirs || []).join("\n");
      $("s_custom_models").value = (v.custom_models || []).join("\n");
      $("s_api_key").type = "password";
      $("btnToggleKeyVis").textContent = "Show";
      $("githubToken").value = "";
      $("githubError").textContent = "";

      const fam = targetModel.family || "qwen4";
      $("settingsActiveModelBadge").textContent = `Per-model · ${modelShort}`;
      $("settingsScopeName").textContent = modelShort;
      const hasCustom = Boolean(state.data.settings.model_settings && state.data.settings.model_settings[targetId]);
      $("btnResetModelSettings").disabled = !hasCustom;
      const isActive = !targetId || targetId === state.data.active_model_id;
      $("btnSaveRestart").textContent = isActive ? "Save & Restart Model" : "Save & Load Model";
      $("settingsHint").textContent = `Model tuning saves for ${modelShort} only; API, storage & app stay global.`;
      arrangeFamilySettings(fam);
      $("otherFamiliesDisclosure").open = false;

      const enabledAgents = new Set(v.agents || []);
      $("agentCheckboxes").innerHTML = (state.data.agents || []).map((a) => {
        const pathText = a.path || a.note;
        const statusBit = enabledAgents.has(a.id)
          ? (a.sync_error ? ` · ⚠ ${a.sync_error}` : (a.sync_detail ? ` · ✓ ${a.sync_detail}` : ""))
          : "";
        return `
        <label class="switch-row">
          <span class="switch-copy"><strong>${esc(a.label)}</strong><span class="mono" style="font-size:11px;word-break:break-all">${esc(pathText)}${esc(statusBit)}</span></span>
          <input class="switch" type="checkbox" role="switch" data-agent="${esc(a.id)}" ${enabledAgents.has(a.id) ? "checked" : ""}/>
        </label>`;
      }).join("");

      syncQuickPills();
      syncMuseMirrors();
      $("settingsError").textContent = "";
      settingsBaseline = collectSettingsPayload();
      if (!settingsModal.open) settingsModal.showModal();
      switchSettingsTab(tab);
      refreshAutotunePreview(false);
      updateSettingsPlanPreview();
    }

    function switchSettingsTab(tab) {
      if (tab === "api") refreshRoutes();
      $("settingsTabs").querySelectorAll(".dlg-nav-btn").forEach((b) => {
        const on = b.dataset.stab === tab;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", String(on));
      });
      document.querySelectorAll(".stab-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.stab !== tab));
    }

    $("settingsTabs").querySelectorAll(".dlg-nav-btn").forEach((b) => { b.onclick = () => switchSettingsTab(b.dataset.stab); });
    $("btnSettings").onclick = () => openSettings("tuning");
    $("btnAgentsSettings").onclick = () => openSettings("api");
    $("btnCloseSettings").onclick = () => settingsModal.close();
    $("btnCancelSettings").onclick = () => settingsModal.close();
    settingsModal.addEventListener("click", (e) => { if (e.target === settingsModal) settingsModal.close(); });
    settingsModal.addEventListener("close", () => {
      if (settingsModal.open) return;
      clearTimeout(state.planTimer);
      state.planTimer = null;
      planSeq++;
      if (planAbort) { planAbort.abort(); planAbort = null; }
      routesSeq++;
      settingsRevision++;
    });

    $("ctxQuickPills").addEventListener("click", (e) => {
      const b = e.target.closest("[data-ctx]");
      if (!b) return;
      settingsEdited();
      $("s_context_size").value = b.dataset.ctx;
      syncQuickPills();
      schedulePlanPreview();
    });
    $("slotQuickPills").addEventListener("click", (e) => {
      const b = e.target.closest("[data-slot]");
      if (!b) return;
      settingsEdited();
      $("s_slots").value = b.dataset.slot;
      syncQuickPills();
      schedulePlanPreview();
    });
    $("autotunePills").addEventListener("click", (e) => {
      const b = e.target.closest("[data-at]");
      if (!b) return;
      $("s_autotune_mode").value = b.dataset.at;
      syncQuickPills();
      refreshAutotunePreview(b.dataset.at !== "custom");
      schedulePlanPreview();
    });
    $("btnApplyAutotune").onclick = () => {
      if ($("s_autotune_mode").value === "custom") $("s_autotune_mode").value = "balanced";
      syncQuickPills();
      refreshAutotunePreview(true);
    };
    $("s_context_size").addEventListener("input", () => { syncQuickPills(); schedulePlanPreview(); });
    $("s_slots").addEventListener("input", () => { syncQuickPills(); schedulePlanPreview(); });

    function syncChannelHelp() {
      const beta = $("s_update_channel").value === "beta";
      const onBeta = /-/.test(state.data?.update?.current || "");
      $("updateChannelHelp").textContent = beta
        ? "Offers test versions as well as stable releases. They get new features first and can contain bugs."
        : onBeta ? "You keep the installed beta until a newer stable release is available." : "Offers finished releases only.";
    }
    $("s_update_channel").addEventListener("change", syncChannelHelp);
    $("s_lan").addEventListener("change", () => {
      const host = $("s_api_host").value.trim();
      if ($("s_lan").checked && (!host || host === "127.0.0.1")) $("s_api_host").value = "0.0.0.0";
      else if (!$("s_lan").checked && host !== "127.0.0.1") $("s_api_host").value = "127.0.0.1";
      const pick = $("s_api_host_pick");
      if (pick && [...pick.options].some((o) => o.value === $("s_api_host").value)) pick.value = $("s_api_host").value;
      updateLanHelper();
    });
    $("s_api_host_pick").addEventListener("change", () => {
      const chosen = $("s_api_host_pick").value;
      $("s_api_host").value = chosen;
      $("s_lan").checked = chosen !== "127.0.0.1";
      updateLanHelper();
    });
    $("s_api_host").addEventListener("input", () => {
      const h = $("s_api_host").value.trim();
      $("s_lan").checked = Boolean(h && h !== "127.0.0.1");
      updateLanHelper();
    });
    $("s_api_port").addEventListener("input", updateLanHelper);
    $("btnCopyLanUrl").onclick = () => {
      const u = $("lanUrlPreview").value;
      if (u) copyText(u, "Copied LAN URL: " + u);
    };
    $("btnCopyFirewall").onclick = () => {
      const script = (state.data && state.data.lan_script) || "";
      if (!script) return;
      const host = ($("s_api_host").value || "0.0.0.0").trim();
      const port = Number($("s_api_port").value) || 8003;
      const stPort = Number($("s_station_port").value) || 8013;
      const cmd = `powershell -ExecutionPolicy Bypass -File "${script}" -ListenAddress ${host} -Port ${port} -StationPort ${stPort}`;
      copyText(cmd, "Copied Windows Firewall PowerShell command");
    };
    $("s_q27_precision").addEventListener("change", () => {
      $("s_extra_env").value = writeA4x2($("s_extra_env").value, $("s_q27_precision").value);
    });
    $("s_extra_env").addEventListener("input", () => {
      $("s_q27_precision").value = readA4x2($("s_extra_env").value);
    });
    $("s_muse_basalt_kv").addEventListener("change", () => {
      $("s_basalt_kv").value = $("s_muse_basalt_kv").value;
      schedulePlanPreview();
    });
    $("s_mistral5_basalt_kv").addEventListener("change", () => {
      $("s_basalt_kv").value = $("s_mistral5_basalt_kv").value;
      schedulePlanPreview();
    });
    $("s_basalt_kv").addEventListener("change", syncMuseMirrors);
    $("s_glimmer_drafting").addEventListener("change", () => {
      $("s_strata_drafting").value = $("s_glimmer_drafting").value;
      schedulePlanPreview();
    });
    $("s_strata_drafting").addEventListener("change", syncMuseMirrors);
    $("s_muse_reasoning_effort").addEventListener("change", () => {
      $("s_reasoning_effort").value = $("s_muse_reasoning_effort").value;
      schedulePlanPreview();
    });
    $("s_mistral5_reasoning_effort").addEventListener("change", () => {
      $("s_reasoning_effort").value = $("s_mistral5_reasoning_effort").value;
      schedulePlanPreview();
    });
    $("s_reasoning_effort").addEventListener("change", syncMuseMirrors);
    $("s_main_first").addEventListener("change", () => {
      if ($("s_main_first").checked && (Number($("s_slots").value) || 1) < 2) {
        $("s_slots").value = "2";
        syncQuickPills();
      }
    });
    $("btnToggleKeyVis").onclick = () => {
      const inp = $("s_api_key");
      const showing = inp.type === "text";
      inp.type = showing ? "password" : "text";
      $("btnToggleKeyVis").textContent = showing ? "Show" : "Hide";
    };
    $("btnGenKey").onclick = () => {
      const bytes = crypto.getRandomValues(new Uint8Array(24));
      const key = "ais-" + btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
      $("s_api_key").value = key;
      settingsEdited();
      $("s_api_key").type = "text";
      $("btnToggleKeyVis").textContent = "Hide";
      toast("Generated API key — save to apply");
    };
    async function changeGithubAccount(action, body, done) {
      const buttons = [$("btnGithubConnect"), $("btnGithubCli"), $("btnGithubDisconnect")];
      buttons.forEach((b) => { b.disabled = true; });
      $("githubError").textContent = "";
      try {
        const res = await api(`/api/github/${action}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        $("githubToken").value = "";
        toast(done(res.github), "good");
        pollState();
      } catch (e) {
        // Inline, because toasts render behind the open settings dialog.
        $("githubError").textContent = e.message;
      } finally {
        buttons.forEach((b) => { b.disabled = false; });
      }
    }
    const connectGithubToken = () => {
      const token = $("githubToken").value.trim();
      if (!token) { $("githubToken").focus(); return; }
      changeGithubAccount("connect", { token }, (g) => `Connected to GitHub as ${g.login}`);
    };
    $("btnGithubConnect").onclick = connectGithubToken;
    $("githubToken").addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); connectGithubToken(); }
    });
    $("btnGithubCli").onclick = () => changeGithubAccount("connect", { use_gh: true }, (g) => `Connected to GitHub as ${g.login}`);
    $("btnGithubDisconnect").onclick = () => changeGithubAccount("disconnect", {}, () => "GitHub account disconnected");
    $("btnCheckUpdates").onclick = async () => {
      requestingCheck = true;
      renderUpdateBanner(state.data);
      try {
        await api("/api/update/check", { method: "POST" });
        state.manualUpdateCheck = true;
        toast("Checking GitHub Releases…");
        pollState();
        setTimeout(pollState, 1200);
      } catch (e) {
        toast("Update check failed: " + e.message, "bad");
      } finally {
        requestingCheck = false;
        renderUpdateBanner(state.data);
      }
    };

    function collectSettingsPayload() {
      const agents = [];
      $("agentCheckboxes").querySelectorAll("input[data-agent]:checked").forEach((cb) => agents.push(cb.dataset.agent));
      return {
        backend: $("s_backend").value,
        autotune_mode: $("s_autotune_mode").value || "balanced",
        context_size: Number($("s_context_size").value) || 0,
        kv_cache: $("s_kv_cache").value,
        slots: Number($("s_slots").value) || 1,
        subagent_context: Number($("s_subagent_context").value) || 0,
        spec_enabled: $("s_spec_enabled").checked,
        vision: $("s_vision").checked,
        main_first: $("s_main_first").checked,
        fit_context: $("s_fit_context").checked,
        second_gpu: $("s_second_gpu").checked,
        idle_unload_minutes: Number($("s_idle_unload_minutes").value) || 0,
        pool_ram_gib: Number($("s_pool_ram_gib").value) || 0,
        pool_reserve_mib: Number($("s_pool_reserve_mib").value) || 512,
        ram_cache_gib: Number($("s_ram_cache_gib").value) || 0,
        strata_kv: $("s_strata_kv").value,
        glimmer_kv: $("s_glimmer_kv").value,
        strata_ple: $("s_strata_ple").value,
        strata_ple_io: $("s_strata_ple_io").value,
        strata_loop: $("s_strata_loop").value,
        strata_drafting: $("s_strata_drafting").value,
        strata_vram_reserve_mib: Number($("s_strata_vram_reserve_mib").value),
        basalt_memory: $("s_basalt_memory").value,
        basalt_loop: $("s_basalt_loop").value,
        basalt_kv: $("s_basalt_kv").value,
        basalt_drafter: $("s_basalt_drafter").value,
        basalt_conversation_cache_gib: Number($("s_basalt_conversation_cache_gib").value),
        basalt_route_tail_skip: Number($("s_basalt_route_tail_skip").value) || 0,
        basalt_route_prior: Number($("s_basalt_route_prior").value) || 0,
        qwen4_profile: $("s_qwen4_profile").value,
        q27_spec: $("s_q27_spec").value,
        q27_kv: $("s_q27_kv").value,
        tuning_profile: $("s_tuning_profile").value,
        reasoning_mode: $("s_reasoning_mode").value,
        chat_template_mode: $("s_chat_template_mode").value,
        reasoning_effort: $("s_reasoning_effort").value,
        draft_tokens: Number($("s_draft_tokens").value) || 0,
        draft_sampling: $("s_draft_sampling").value || "probabilistic",
        storage_dir: $("s_storage_dir").value.trim(),
        models_dir: $("s_models_dir").value.trim(),
        scan_dirs: $("s_scan_dirs").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean),
        custom_models: $("s_custom_models").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean),
        api_host: $("s_api_host").value.trim() || "127.0.0.1",
        api_port: Number($("s_api_port").value) || 8003,
        station_port: Number($("s_station_port").value) || 8013,
        api_key: $("s_api_key").value.trim(),
        lan: $("s_lan").checked,
        agents,
        autostart: $("s_autostart").checked,
        check_updates: $("s_check_updates").checked,
        update_channel: $("s_update_channel").value,
        close_action: $("s_close_action").value,
        llama_server_bin: $("s_llama_server_bin").value.trim(),
        extra_args: $("s_extra_args").value.trim(),
        extra_env: $("s_extra_env").value.trim(),
      };
    }

    let planSeq = 0, planAbort = null;
    async function updateSettingsPlanPreview() {
      if (!settingsModal.open) return;
      clearTimeout(state.planTimer);
      state.planTimer = null;
      if (planAbort) planAbort.abort();
      const seq = ++planSeq;
      const controller = new AbortController();
      planAbort = controller;
      try {
        const body = collectSettingsPayload();
        if (state.settingsModelId) body.model = state.settingsModelId;
        const res = await api("/api/plan", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          signal: controller.signal,
        });
        if (!settingsModal.open || seq !== planSeq) return;
        const warn = (res.plan && res.plan.warnings && res.plan.warnings.length) ? ` · ⚠ ${res.plan.warnings[0]}` : "";
        $("settingsPlanText").textContent = `${res.model_id}: ${res.summary}${warn}`;
        $("settingsPlanText").style.color = res.ok ? "var(--good)" : "var(--bad)";
      } catch (e) {
        if (!settingsModal.open || seq !== planSeq || e?.name === "AbortError") return;
        $("settingsPlanText").textContent = "Validation error: " + e.message;
        $("settingsPlanText").style.color = "var(--bad)";
      } finally {
        if (planAbort === controller) planAbort = null;
      }
    }

    function schedulePlanPreview() {
      if (!settingsModal.open) return;
      clearTimeout(state.planTimer);
      state.planTimer = setTimeout(updateSettingsPlanPreview, 150);
    }
    settingsModal.addEventListener("change", schedulePlanPreview);

    async function persistSettings(restart) {
      const baseline = settingsBaseline;
      const submitted = collectSettingsPayload();
      const target = state.settingsModelId;
      // Only write edits from this dialog. Another window may have changed other fields.
      const patch = Object.fromEntries(Object.entries(submitted).filter(([key, value]) =>
        JSON.stringify(value) !== JSON.stringify(baseline[key])));
      if ("lan" in patch) patch.api_host = submitted.api_host;
      const res = await api("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({...patch, target_model: target || undefined, restart}),
      });

      // A successful POST can be followed by another open before the next state poll.
      const settings = state.data.settings;
      const perModel = settings.per_model_keys || Object.keys(settings.defaults || {});
      const effective = getModelEffectiveSettings(target);
      for (const [key, value] of Object.entries(patch)) {
        if (!target || !perModel.includes(key) || target === state.data.active_model_id) settings.values[key] = value;
      }
      if (target && perModel.some(key => key in patch)) {
        const values = {...effective, ...patch};
        const overrides = perModel.filter(key => values[key] !== settings.defaults[key]);
        if (overrides.length) settings.model_settings[target] = Object.fromEntries(overrides.map(key => [key, values[key]]));
        else delete settings.model_settings[target];
      }
      if (settingsBaseline === baseline) settingsBaseline = submitted;
      return res;
    }

    async function syncAgentsNow(saveFirst = false) {
      try {
        const revision = saveFirst ? ++settingsRevision : settingsRevision;
        if (saveFirst) await persistSettings(false);
        const res = await api("/api/agents/sync", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
        const list = res.agents || [];
        await pollState();
        if (settingsModal.open && revision === settingsRevision) openSettings("api", state.settingsModelId);
        if (!list.length) {
          toast("No coding agents opted in — toggle an agent on first", "warn");
          return;
        }
        const bad = list.filter((r) => !r.ok);
        if (bad.length) {
          toast(`Agent sync issue: ${bad.map((r) => `${r.id} (${r.error || r.status})`).join("; ")}`, "warn");
        } else {
          toast(`Synced ${list.length} agent config${list.length === 1 ? "" : "s"} (${list.map((r) => r.id).join(", ")})`, "good");
        }
      } catch (e) {
        toast("Agent sync failed: " + e.message, "bad");
      }
    }
    $("btnSyncAgents").onclick = () => syncAgentsNow(false);
    $("btnSyncAgentsModal").onclick = () => syncAgentsNow(true);

    async function saveSettings(restart) {
      const revision = ++settingsRevision;
      $("settingsError").textContent = "";
      $("btnSaveOnly").disabled = $("btnSaveRestart").disabled = true;
      try {
        const targetModel = state.catalog.find((m) => m.id === state.settingsModelId) || {};
        const modelShort = targetModel.short || state.settingsModelId || "model";
        const res = await persistSettings(restart);
        presetKey = "";
        if (revision === settingsRevision) settingsModal.close();
        const agRes = res.agent_results || [];
        const agBad = agRes.filter((r) => !r.ok);
        if (agBad.length) {
          toast(`Saved for ${modelShort}, but agent config failed: ${agBad.map((r) => `${r.id}: ${r.error || r.status}`).join("; ")}`, "warn");
        } else if (res.restarted) {
          toast(res.message === "Started" ? `Saved for ${modelShort} — downloading required files & starting…` : `Saved for ${modelShort} & starting…`, "good");
          setView("telemetry");
        } else if (restart && res.message) {
          toast(`Saved for ${modelShort} — ${res.message}`, "good");
        } else if (agRes.some((r) => r.changed)) {
          toast(`Saved settings & wrote agent configs (${agRes.filter((r) => r.ok).map((r) => r.id).join(", ")})`, "good");
        } else {
          toast(`Saved settings for ${modelShort}`, "good");
        }
        pollState().then(() => refreshCatalog(true));
      } catch (e) {
        if (settingsModal.open) $("settingsError").textContent = "Invalid setting: " + e.message;
        else toast("Invalid setting: " + e.message, "bad");
      } finally {
        $("btnSaveOnly").disabled = $("btnSaveRestart").disabled = false;
      }
    }
    $("btnResetModelSettings").onclick = async () => {
      const btn = $("btnResetModelSettings");
      const targetId = state.settingsModelId || (state.data && state.data.active_model_id) || "";
      if (!targetId || btn.disabled) return;
      const scopeName = $("settingsScopeName").textContent || targetId;
      const rev = ++settingsRevision;
      btn.disabled = true;
      try {
        await api("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target_model: targetId, reset_model: true, restart: false }),
        });
        presetKey = "";
        await pollState();
        if (settingsModal.open && rev === settingsRevision) openSettings("tuning", targetId);
        toast(`Reset ${scopeName} to Auto defaults`, "good");
        refreshCatalog(true);
      } catch (e) {
        toast("Reset failed: " + e.message, "bad");
      } finally {
        const currentId = state.settingsModelId || (state.data && state.data.active_model_id) || "";
        btn.disabled = !Boolean(state.data?.settings?.model_settings?.[currentId]);
      }
    };
    $("btnSaveOnly").onclick = () => saveSettings(false);
    $("btnSaveRestart").onclick = () => saveSettings(true);

    // Boot
    pollState();
    setInterval(() => { if (!pendingPoll) pollState(); }, 1200);
  })();
