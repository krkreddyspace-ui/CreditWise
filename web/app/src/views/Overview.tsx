import { type PointerEvent, useEffect, useState } from "react";
import type { ApplicantProfile, SinglePredictionResponse } from "@shared/types";
import { api } from "../api/client";
import { DownloadIcon } from "../components/Icons";
import { buildPreloadedPortfolioRows, buildScoredBatchCsv } from "../domain/csv";

const sample = buildPreloadedPortfolioRows(250);
const bands = ["Low Risk", "Medium Risk", "High Risk"];
const colors = ["#60dfbc", "#ffc573", "#ff8291"];
type Scores = SinglePredictionResponse[];
const percent = (n: number) => (n * 100).toFixed(1) + "%";

function RiskCurve({ scores }: { scores: Scores }) {
  const [byAge, setByAge] = useState(false);
  const [index, setIndex] = useState<number | null>(null);
  function scrub(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    setIndex(Math.max(0, Math.min(9, Math.round(9 * (event.clientX - box.left) / box.width))));
  }
  const bins = Array.from({ length: 10 }, (_, i) => ({
    label: byAge ? String(21 + i * 6) : i * 10 + "%",
    count: 0, total: 0,
  }));
  scores.forEach(({ probability }, i) => {
    const row = sample[i];
    const value = byAge ? (row.age - 21) / 6 : row.RevolvingUtilizationOfUnsecuredLines * 10;
    const bin = bins[Math.min(9, Math.floor(value))];
    bin.count++;
    bin.total += probability;
  });
  const means = bins.map(bin => bin.count ? bin.total / bin.count : null);
  const max = Math.max(.08, Math.ceil(Math.max(...means.map(value => value ?? 0)) * 12.5) / 12.5);
  const ys = means.map(value => value === null ? null : 180 - 180 * value / max);
  const segments: string[] = [];
  let segment: Array<{ x: number; y: number }> = [];
  ys.forEach((y, i) => {
    if (y === null) {
      if (segment.length) segments.push(segment.map((point, j) => `${j ? "L" : "M"}${point.x} ${point.y}`).join(" "));
      segment = [];
    } else {
      segment.push({ x: i * 60, y });
    }
  });
  if (segment.length) segments.push(segment.map((point, i) => `${i ? "L" : "M"}${point.x} ${point.y}`).join(" "));
  const curve = segments.join(" ");
  const label = (i: number) => bins[i].label + (i === 9 ? "+" : " to below " + bins[i+1].label);
  const binReading = (i: number) => means[i] === null ? "No profiles" : percent(means[i]!);
  return <section className="studio-card">
    <div className="card-line">
      <h2>Default probability</h2>
      <select aria-label="Group probability by" value={byAge ? "age" : "utilization"}
        onChange={event => setByAge(event.target.value === "age")}>
        <option value="utilization">By utilization</option><option value="age">By age</option>
      </select>
    </div>
    <div className="mean"><strong>{percent(scores.reduce((sum, s) => sum + s.probability, 0) / scores.length)}</strong> Portfolio average</div>
    <p className="muted-text">Each point shows the average predicted probability for that group.</p>
    <div className="plot" key={String(byAge)} role="slider" tabIndex={0}
      aria-label={"Mean probability by " + (byAge ? "age" : "credit utilization")}
      aria-valuemin={0} aria-valuemax={9} aria-valuenow={index ?? 0}
      aria-valuetext={label(index ?? 0) + ", " + binReading(index ?? 0)}
      onFocus={() => setIndex(i => i ?? 0)} onBlur={() => setIndex(null)}
      onKeyDown={event => {
        const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, Home: -9, End: 9 }[event.key];
        if (step) {
          event.preventDefault();
          setIndex(Math.max(0, Math.min(9, (index ?? 0) + step)));
        }
      }}
      onPointerLeave={event => { if (event.pointerType === "mouse") setIndex(null); }}
      onPointerDown={scrub} onPointerMove={scrub}>
      {[0,1,2,3,4].map(i => <span className="tick" key={i} style={{bottom: i*25+"%"}}>{Math.round(max*i*25)}%</span>)}
      <svg width="100%" height="100%" viewBox="0 0 540 180" preserveAspectRatio="none" aria-hidden="true">
        <path d={curve} fill="none" stroke="#ae99ff" strokeWidth="3" vectorEffect="non-scaling-stroke"/>
      </svg>
      {bins.map((bin,i) => <span className="axis-label" key={i} style={{left: i*100/9+"%"}}>{bin.label}{i===9 && "+"}</span>)}
      {index !== null && <div className="guide" style={{left: index*100/9+"%"}}>
        {ys[index] !== null && <i style={{top: ys[index]!/1.8+"%"}}/>}
        <div style={index > 4 ? {right: 6} : {left: 6}}>{label(index)}<br/><b>{binReading(index)}</b> · {bins[index].count} profiles</div>
      </div>}
    </div>
  </section>;
}

function RiskMix({ scores, filter, toggle }: { scores: Scores; filter: string; toggle: (band: string) => void }) {
  const counts = bands.map(b => scores.filter(s => s.risk_category === b).length);
  return <section className="studio-card">
    <h2>Risk distribution</h2>
    <div className="ring">
      <svg viewBox="0 0 120 120" aria-hidden="true">
        {counts.map((n,i) => {
          const start = counts.slice(0,i).reduce((a,b) => a+b, 0) * 100 / scores.length;
          const size = n * 100 / scores.length;
          return n > 0 && <circle key={i} cx="60" cy="60" r="52" fill="none" stroke={colors[i]} strokeWidth="13"
            pathLength="100" strokeDasharray={size - Math.min(size/4, .85) + " 100"} strokeDashoffset={-start}
            opacity={filter && filter !== bands[i] ? .24 : 1} onClick={() => toggle(bands[i])}/>;
        })}
      </svg>
      <strong>{scores.length}</strong>Applicants
    </div>
    {bands.map((b,i) => <button className="band" key={b} onClick={() => toggle(b)}
      aria-pressed={filter === b} aria-controls="explorer">
      <i style={{background: colors[i]}}/>{b}<b>{counts[i]}</b><span>{percent(counts[i]/scores.length)}</span>
    </button>)}
  </section>;
}

export function Overview({ onAssess }: { onAssess: (profile?: ApplicantProfile) => void }) {
  const [scores, setScores] = useState<Scores>([]);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [filter, setFilter] = useState("");
  const [page, setPage] = useState(0);
  const [sort, setSort] = useState("original");

  useEffect(() => {
    const controller = new AbortController();
    api.predictBatch(sample, true, controller.signal).then(result => {
      if (controller.signal.aborted) return;
      if (result.predictions.length !== sample.length) throw Error("Incomplete sample");
      setScores(result.predictions);
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => controller.abort();
  }, [attempt]);

  function download() {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([buildScoredBatchCsv(sample, scores)], { type: "text/csv" }));
    link.download = "creditwise-simulated-portfolio.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  const rows = scores.map((score,i) => ({score, i, profile: sample[i]}))
    .filter(row => !filter || row.score.risk_category === filter);
  if (sort !== "original") rows.sort((a,b) => (a.score.probability-b.score.probability)*(sort === "high" ? -1 : 1));
  const pages = Math.ceil(rows.length / 10);
  return <div className="overview">
    <section className="silk">
      <h1>Portfolio overview</h1>
      <p>Explore credit risk across {sample.length} simulated applicants.</p>
      <div className="head-actions">
        <button className="btn btn--primary" onClick={() => onAssess()}><span aria-hidden="true">＋</span> New assessment</button>
        <button className="btn btn--secondary" disabled={!scores.length} onClick={download}><DownloadIcon/> Export CSV</button>
      </div>
    </section>
    {failed ? <div className="studio-card" role="alert">Couldn’t score the sample portfolio. <button className="btn btn--secondary"
      onClick={() => { setFailed(false); setAttempt(a => a+1); }}>Retry</button></div>
    : !scores.length ? <div className="studio-card loading-portfolio" role="status">Scoring simulated applicants…</div>
    : <>
      <div className="analytics">
        <RiskCurve scores={scores}/>
        <RiskMix scores={scores} filter={filter} toggle={b => { setFilter(b === filter ? "" : b); setPage(0); }}/>
      </div>
      <section className="studio-card" id="explorer">
        <div className="card-line">
          <h2>Applicant explorer <small>{rows.length}</small></h2>
          {filter && <button className="btn btn--secondary btn--xs" onClick={() => { setFilter(""); setPage(0); }}>{filter} ×</button>}
          <select aria-label="Order applicants" value={sort} onChange={e => { setSort(e.target.value); setPage(0); }}>
            <option value="original">Applicant ID</option><option value="high">Highest risk</option><option value="low">Lowest risk</option>
          </select>
        </div>
        <div className="sample-scroll">
          <table>
            <thead><tr>{["Applicant","Age","Monthly income","Utilization","Default probability","Risk tier",""].map(h => <th key={h}>{h}</th>)}</tr></thead>
            <tbody>{rows.slice(page*10,page*10+10).map(({i,profile,score}) =>
              <tr key={i}>
                <td>CW-{String(i+1).padStart(3,"0")}</td><td>{profile.age}</td><td>${profile.MonthlyIncome?.toLocaleString("en-US")}</td>
                <td>{percent(profile.RevolvingUtilizationOfUnsecuredLines)}</td><td>{percent(score.probability)}</td>
                <td><span style={{color: colors[bands.indexOf(score.risk_category)]}}>● {score.risk_category}</span></td>
                <td><button className="btn btn--xs btn--secondary" onClick={() => onAssess(profile)}>Assess →</button></td>
              </tr>)}</tbody>
          </table>
        </div>
        {pages ? <div className="paging"><button className="btn btn--secondary btn--xs" disabled={!page} onClick={() => setPage(page-1)}>Previous</button>
          {page+1} / {pages}<button className="btn btn--secondary btn--xs" disabled={page+1 >= pages} onClick={() => setPage(page+1)}>Next</button></div> : <p>No applicants in this tier.</p>}
      </section>
    </>}
  </div>;
}
