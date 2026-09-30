// CSV fixtures for the workflow and pseudo-random specs. Every builder is
// deterministic (no Math.random) so a failing run replays exactly.
//
// The "well-formed" generator models oral one-compartment profiles with a
// subject-specific elimination rate, so terminal phases exist and differ
// between subjects; the EDGE_FILES then break that shape in the ways real
// exports do (clock times, BLQ strings, duplicated samples, wrong headers ...).

const TIMES = [0, 0.5, 1, 2, 4, 8, 12, 24];

function conc(t, i) {
  const ke = 0.08 + 0.01 * (i % 7);
  const ka = 1.2;
  const c = 100 * (Math.exp(-ke * t) - Math.exp(-ka * t));
  return Math.max(0, Math.round(c * 1000) / 1000);
}

function toCsv(rows, header) {
  const cols = header || Object.keys(rows[0]);
  const quote = (v) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  return [cols.map(quote).join(",")].concat(rows.map((r) => cols.map((c) => quote(r[c])).join(","))).join("\n") + "\n";
}

function profiles(n, opts) {
  const o = Object.assign({ times: TIMES, dose: (i) => 100, route: "extravascular", idOf: (i) => "S" + String(i + 1).padStart(3, "0") }, opts);
  const rows = [];
  for (let i = 0; i < n; i++) {
    for (const t of o.times) {
      rows.push({ USUBJID: o.idOf(i), ACTUAL_TIME: t, CONC: conc(t, i), DOSE: o.dose(i), ROUTE: o.route });
    }
  }
  return rows;
}

const good = (n = 6) => toCsv(profiles(n));

// Three dose levels (50 / 100 / 200), four subjects each, exposure
// proportional to dose. Two subjects in the top dose group were only sampled
// up to 2 h, so they have no terminal phase: half-life and AUCinf are missing
// for them and the group summaries have n = 2 for those parameters.
function multiDose() {
  const rows = [];
  const doses = [50, 100, 200];
  let k = 0;
  doses.forEach((dose) => {
    for (let j = 0; j < 4; j++, k++) {
      const short = dose === 200 && j >= 2;
      const times = short ? [0, 0.5, 1, 2] : TIMES;
      times.forEach((t) => {
        rows.push({ USUBJID: "D" + dose + "-" + (j + 1), ACTUAL_TIME: t, CONC: Math.round(conc(t, k) * (dose / 100) * 1000) / 1000, DOSE: dose, ROUTE: "extravascular" });
      });
    }
  });
  return toCsv(rows);
}

function mutate(n, fn) {
  const rows = profiles(n);
  fn(rows);
  return toCsv(rows);
}

// name, csv, and what the app is expected to say about it.
//   qc: highest QC severity expected ("error" | "warning" | "none"); undefined = don't assert
//   rejected: the server should refuse the file outright (no dataset change)
const EDGE_FILES = [
  { name: "clock-times.csv", qc: "error", csv: mutate(4, (r) => { r.forEach((x, i) => { x.ACTUAL_TIME = "0" + (i % 9) + ":30"; }); }) },
  { name: "negative-conc.csv", qc: "error", csv: mutate(4, (r) => { r[3].CONC = -2.5; }) },
  { name: "blq-strings.csv", qc: "warning", csv: mutate(4, (r) => { r[1].CONC = "BLQ"; r[9].CONC = "<0.5"; }) },
  { name: "missing-conc.csv", qc: "warning", csv: mutate(4, (r) => { r[4].CONC = ""; r[12].CONC = ""; }) },
  { name: "duplicate-times.csv", qc: "warning", csv: mutate(4, (r) => { r[3].ACTUAL_TIME = r[2].ACTUAL_TIME; }) },
  { name: "unsorted.csv", csv: (() => { const r = profiles(4); return toCsv(r.slice().reverse()); })() },
  { name: "single-subject.csv", csv: good(1) },
  { name: "two-point-profile.csv", qc: "warning", csv: toCsv(profiles(3).filter((x, i) => !(x.USUBJID === "S002" && i % 8 > 1))) },
  { name: "all-zero-profile.csv", qc: "warning", csv: mutate(3, (r) => { r.filter((x) => x.USUBJID === "S002").forEach((x) => { x.CONC = 0; }); }) },
  { name: "dose-varies.csv", qc: "warning", csv: mutate(3, (r) => { r[2].DOSE = 200; }) },
  { name: "numeric-ids.csv", csv: toCsv(profiles(5, { idOf: (i) => i + 1 })) },
  { name: "quoted-commas.csv", csv: toCsv(profiles(3, { idOf: (i) => 'Site A, "Subj" ' + (i + 1) })) },
  { name: "long-ids.csv", csv: toCsv(profiles(3, { idOf: (i) => "SUBJECT-WITH-A-VERY-LONG-IDENTIFIER-" + "X".repeat(40) + "-" + i })) },
  { name: "unrecognised-headers.csv", csv: toCsv(profiles(4).map((r) => ({ "Subject ID": r.USUBJID, "Time (h)": r.ACTUAL_TIME, "Conc, ng/mL": r.CONC, "Dose mg": r.DOSE, Route: r.ROUTE }))) },
  { name: "extra-columns.csv", csv: toCsv(profiles(4).map((r, i) => Object.assign({}, r, { SEX: i % 2 ? "M" : "F", WT: 60 + i, NOTE: 'comment, with "quotes"' }))) },
  { name: "wide-60-columns.csv", csv: toCsv(profiles(3).map((r) => { const x = Object.assign({}, r); for (let k = 0; k < 55; k++) { x["EXTRA" + k] = k; } return x; })) },
  { name: "tiny-and-huge.csv", csv: mutate(3, (r) => { r.forEach((x, i) => { x.CONC = i % 2 ? x.CONC * 1e-12 : x.CONC * 1e9; }); }) },
  { name: "flat-profile.csv", qc: "none", csv: mutate(3, (r) => { r.filter((x) => x.USUBJID === "S002").forEach((x, i) => { x.CONC = i === 0 ? 0 : 5; }); }) },
  { name: "rising-only.csv", csv: mutate(3, (r) => { r.filter((x) => x.USUBJID === "S001").forEach((x, i) => { x.CONC = i * 3; }); }) },
  { name: "crlf-and-bom.csv", csv: "﻿" + good(3).replace(/\n/g, "\r\n") + "\r\n\r\n" },
  { name: "many-subjects.csv", csv: good(150) },
  { name: "header-only.csv", rejected: true, csv: "USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE\n" },
  { name: "empty.csv", rejected: true, csv: "" },
  { name: "not-a-csv.csv", csv: "this is not\na csv file at all; it is prose.\n" },
  { name: "semicolon-delimited.csv", csv: good(3).replace(/,/g, ";") }
];

module.exports = { good, multiDose, profiles, toCsv, EDGE_FILES, TIMES };
