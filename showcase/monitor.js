"use strict";
// Dark console palette; canvas.js colours suit the light field-notes page.
const paint = {alert: "#ff8a5c", ref: "#a9a4ff", text: "#c9cbe0", quiet: "#7f86a0", ring: "#2b3245"}, trail = 8, fresh = 1;

// The ADR-044 rule (zone turns from clear to occupied) on quarter-second display samples.
// shortcut: coarser than the exported full-rate notices, so only the exported radius is measured.
function notices(tracks, rule, radius) {
  const low = rule.min_height_m ?? -Infinity, spans = [];
  for (const [id, rows] of Object.entries(tracks)) {
    let inside = false, start = null, previous = null;
    const close = end => { if (start !== null && end - start >= rule.dwell_s) spans.push([start + rule.dwell_s, end, Number(id)]); start = null; };
    for (const [t, x, y, z] of rows) {
      const r = Math.hypot(x, y);
      if (r < radius && z >= low) inside = true;
      else if (r > radius + rule.margin_m || z < low) inside = false;
      if (inside && start === null) start = t;
      if (!inside && start !== null) close(previous);
      previous = t;
    }
    close(previous);
  }
  spans.sort((a, b) => a[0] - b[0]);
  const onsets = [];
  let occupied = -Infinity;
  for (const [start, stop, id] of spans) { if (start > occupied) onsets.push([start, id]); occupied = Math.max(occupied, stop); }
  return onsets;
}

function latest(rows, time) {
  let low = 0, high = rows.length;
  while (low < high) { const mid = (low + high) >> 1; rows[mid][0] <= time ? low = mid + 1 : high = mid; }
  return low - 1;
}

async function init() {
  const [monitor, field] = await Promise.all(["assets/monitor.json", "assets/field-study.json"].map(async path => {
    const response = await fetch(path);
    if (!response.ok) throw Error(`Could not load ${path}`);
    return response.json();
  }));
  const {tracks, truth, presence, audit, zone, duration_s: end} = monitor;
  const exported = zone.radius_m, low = zone.min_height_m ?? -Infinity, counts = field.counts;
  let radius = exported, alerts = monitor.alerts, time = Math.min(presence[0]?.[0] + 2 || 0, end), running = !matchMedia("(prefers-reduced-motion: reduce)").matches, last = null, frame = null;

  el("source").textContent = monitor.source;
  el("end").textContent = end.toFixed(1) + " s";
  el("seek").max = end;
  el("radius").value = exported;
  el("audit-radius").textContent = exported + " m";
  el("recall").innerHTML = `${audit.alerted_episodes}<small> of ${audit.presence_episodes}</small>`;
  el("gate").textContent = zone.min_height_m === null ? "any height" : `${zone.min_height_m} m above the rig`;
  // Diagnostic, not the audit: signed time from each Leica entry to its nearest notice.
  const offsets = presence.map(([start]) => monitor.alerts.reduce((best, [t]) => Math.abs(t - start) < Math.abs(best) ? t - start : best, Infinity));
  el("timing").innerHTML = offsets.map(dt => Number.isFinite(dt) ? (dt > 0 ? "+" : "−") + Math.abs(dt).toFixed(2) : "—").join(" · ") + "<small> s</small>";
  el("false").textContent = audit.false_alerts;
  el("negative").textContent = (audit.reviewed_negative_hours * 3600).toFixed(0) + " s";


  function draw() {
    const {ctx, w, h} = surface("map"), scale = Math.min(w, h) / 2 / 19, cx = w / 2, cy = h / 2 + 6;
    const pixel = ([x, y]) => [cx + x * scale, cy - y * scale];
    for (let r = 5; r <= 15; r += 5) {
      ctx.beginPath(); ctx.arc(cx, cy, r * scale, 0, Math.PI * 2); ctx.strokeStyle = paint.ring; ctx.lineWidth = 1; ctx.stroke();
      caption(ctx, r + " m", cx + r * scale * .71 + 3, cy - r * scale * .71 - 3, paint.quiet);
    }
    ctx.beginPath(); ctx.arc(cx, cy, radius * scale, 0, Math.PI * 2);
    ctx.fillStyle = paint.alert + "14"; ctx.fill(); ctx.setLineDash([5, 4]); ctx.strokeStyle = paint.alert; ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = paint.ref; ctx.fillRect(cx - 4, cy - 4, 8, 8); caption(ctx, "RIG", cx + 7, cy + 12, paint.ref);

    const reference = truth[Math.max(latest(truth, time), 0)];
    const [rx, ry] = pixel(reference.slice(1));
    ctx.beginPath(); ctx.moveTo(rx, ry - 6); ctx.lineTo(rx + 6, ry); ctx.lineTo(rx, ry + 6); ctx.lineTo(rx - 6, ry); ctx.closePath();
    ctx.strokeStyle = paint.ref; ctx.lineWidth = 1.5; ctx.stroke();

    const active = [];
    for (const [id, rows] of Object.entries(tracks)) {
      const i = latest(rows, time);
      if (i < 0 || time - rows[i][0] > fresh) continue;
      const [t, x, y, z] = rows[i], inside = Math.hypot(x, y) < radius && z >= low, color = inside ? paint.alert : paint.quiet;
      const history = rows.slice(0, i + 1).filter(r => r[0] > time - trail).map(r => pixel(r.slice(1)));
      line(ctx, history, color + "99", 1.6);
      const [px, py] = pixel([x, y]);
      dot(ctx, px, py, inside ? 5 : 3.5, color);
      caption(ctx, id, px + 7, py - 6, inside ? paint.alert : paint.text);
      const previous = rows[Math.max(i - 1, 0)], dt = t - previous[0];
      active.push({id, range: Math.hypot(x, y), z, speed: dt > 0 ? Math.hypot(x - previous[1], y - previous[2], z - previous[3]) / dt : 0, inside});
    }
    active.sort((a, b) => b.inside - a.inside || a.range - b.range);
    el("tracks").replaceChildren(...active.map(track => {
      const row = document.createElement("tr");
      if (track.inside) row.className = "inside";
      for (const text of [track.id, track.range.toFixed(1) + " m", track.z.toFixed(1) + " m", track.speed.toFixed(1) + " m/s", track.inside ? "INSIDE" : track.range < radius ? "below gate" : "outside"]) {
        const cell = document.createElement("td"); cell.textContent = text; row.append(cell);
      }
      return row;
    }));
    el("no-tracks").hidden = active.length > 0;

    const inside = active.filter(track => track.inside).length, state = el("zone-state");
    state.textContent = inside ? `INCURSION · ${inside} track${inside > 1 ? "s" : ""}` : "CLEAR";
    state.className = inside ? "alarm" : "clear";
    el("active").textContent = active.length;
    const past = alerts.filter(([t]) => t <= time);
    el("notices").textContent = past.length;
    el("clock").textContent = time.toFixed(1) + " s";
    el("seek").value = time;
    el("log").replaceChildren(...past.slice(-12).reverse().map(([t, id]) => {
      const item = document.createElement("li");
      item.textContent = `T+${t.toFixed(1)} s · Zone occupied · Track ${id}`;
      return item;
    }));

    const {ctx: s, w: sw, h: sh} = surface("sensors"), sensors = Object.keys(counts), bins = counts[sensors[0]].length;
    const peak = Math.max(...sensors.flatMap(name => counts[name]));
    sensors.forEach((name, row) => {
      const y = 6 + row * 20;
      caption(s, name.toUpperCase(), 0, y + 9, paint.text);
      counts[name].forEach((count, bin) => {
        s.fillStyle = `rgba(169,164,255,${.1 + .9 * count / peak})`;
        s.fillRect(58 + (sw - 62) * bin / bins, y, Math.max((sw - 62) / bins, 1), 12);
      });
    });
    const cursor = 58 + (sw - 62) * time / end;
    line(s, [[cursor, 0], [cursor, sh]], paint.alert, 1.5);

    const {ctx: g, w: gw, h: gh} = surface("timeline"), at = t => 8 + (gw - 16) * t / end;
    for (const [start, stop] of presence) { g.fillStyle = paint.ref + "55"; g.fillRect(at(start), 14, Math.max(at(stop) - at(start), 2), 20); }
    for (const [t] of alerts) line(g, [[at(t), 38], [at(t), 52]], paint.alert, 1.5);
    caption(g, "Leica in zone (exported radius)", 8, 10, paint.text);
    caption(g, "Notices", 8, 63, paint.alert);
    line(g, [[at(time), 0], [at(time), gh]], paint.text, 1.5);
  }

  function animate(now) {
    frame = null;
    if (last !== null) time = (time + Math.min((now - last) / 1000, .15) * Number(el("rate").value)) % end;
    last = now; draw();
    if (running) frame = requestAnimationFrame(animate);
  }
  function setPlaying(value) {
    running = value; last = null;
    if (frame !== null) cancelAnimationFrame(frame);
    frame = running ? requestAnimationFrame(animate) : null;
    el("play").textContent = running ? "Pause" : "Play";
    el("play").setAttribute("aria-label", running ? "Pause replay" : "Play replay");
    draw();
  }
  function setRadius(value) {
    radius = value;
    alerts = radius === exported ? monitor.alerts : notices(tracks, zone, radius);
    el("radius-value").textContent = radius + " m";
    el("radius-note").textContent = radius === exported
      ? `Notices and the audit are measured at ${exported} m from full-rate tracks.`
      : `Display re-scored at ${radius} m from quarter-second samples. The measured audit is for ${exported} m.`;
    draw();
  }
  el("radius").oninput = event => setRadius(Number(event.target.value));
  el("play").onclick = () => setPlaying(!running);
  el("seek").oninput = event => { time = Number(event.target.value); setPlaying(false); };
  el("report").onclick = () => {
    const report = {
      generated: new Date().toISOString(),
      source: monitor.source,
      attribution: monitor.attribution,
      frame: monitor.frame,
      zone_radius_m: radius,
      notices: alerts.map(([t, id]) => ({t_s: t, track_id: id})),
      leica_zone_episodes_s: presence,
      measured_audit: radius === exported ? audit : `measured at ${exported} m only`,
      note: "Replay of recorded data; not a live feed."
    };
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type: "application/json"}));
    link.download = `athenaaero-incident-report-${radius}m.json`;
    link.click();
    URL.revokeObjectURL(link.href);
  };
  new ResizeObserver(draw).observe(el("console"));
  document.addEventListener("visibilitychange", () => { last = null; });
  setRadius(exported);
  setPlaying(running);
}
init().catch(error => { console.error(error); el("notice").textContent = "The monitor data could not load. Refresh to try again."; el("play").disabled = true; el("seek").disabled = true; });
