#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tap_out_simpy.py
================
Model Discrete Event Simulation (SimPy) gerbang keluar (tap-out) dengan dua jenis
gerbang: Karcis dan RFID. Seluruh model waktu layanan diturunkan dari
Cleansed_selasa_rabu.csv.

Tahapan
-------
  fit     : baca + validasi data, uji statistik, fitting distribusi, pilih model input
  sim     : simulasi skenario (As-Is, Full RFID, Full Karcis) + sensitivitas laju kedatangan
  verify  : verifikasi mesin simulasi (M/M/1, M/G/1 Pollaczek-Khinchine, invarian, CRN)
  all     : fit -> verify -> sim

Contoh
------
  python tap_out_simpy.py --csv Cleansed_selasa_rabu.csv --out hasil --stage all
  python tap_out_simpy.py --csv Cleansed_selasa_rabu.csv --out hasil --stage sim --reps 300
  python tap_out_simpy.py --csv Cleansed_selasa_rabu.csv --out hasil --config config.json

Struktur model
--------------
  - Setiap sel (hari x sesi) adalah SATU simulasi terminating selama durasi sesi (3600 s
    dari label sesi). Kedatangan berhenti di T, lalu sistem dikosongkan (drain) agar
    tidak ada sensor (censoring) pada waktu tunggu.
  - Kedatangan: proses Poisson homogen. Tiap kendaraan memilih tipe gerbang
    (RFID dengan peluang p_rfid, selain itu Karcis).
  - Tiap jalur = simpy.Resource(capacity=1), disiplin FIFO. Dalam satu tipe gerbang,
    kendaraan memilih jalur dengan (antrian + sedang dilayani) paling sedikit
    (join-the-shortest-queue, seri diputus ke indeks terendah).
  - Waktu layanan = waktu sejak kendaraan berada di posisi terdepan sampai keluar,
    persis definisi pengukuran data. Disampel lewat inverse-CDF dari model input.
  - Common Random Numbers (CRN): ketiga skenario memakai aliran kedatangan, uniform
    pemilihan tipe, dan uniform waktu layanan yang SAMA pada replikasi yang sama.

Satuan waktu: detik (asumsi, lihat ASUMSI_DAN_KETERBATASAN.md).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import simpy
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANE_TYPES = ("Karcis", "RFID")
CONF_V = 0.99   # tingkat CI uji statistik verifikasi (banyak uji sekaligus, lihat verify_engine)
GROUPS = ("Semua", "Karcis", "RFID")
METRICS = ("Wq_mean", "Wq_p95", "Wq_max", "P_wait_gt0", "P_wait_gt_thr",
           "W_mean", "W_p95", "Lq_avg", "Lq_max", "util", "load", "served",
           "overtime_s", "n_arrivals")

CANDIDATES = {
    "gamma": stats.gamma,
    "lognorm": stats.lognorm,
    "weibull_min": stats.weibull_min,
    "invgauss": stats.invgauss,
    "expon": stats.expon,
}


# =============================================================================
# 0. Konfigurasi
# =============================================================================
@dataclass
class Config:
    csv_path: str = "Cleansed_selasa_rabu.csv"
    out_dir: str = "hasil_simulasi"
    seed: int = 20261006
    n_reps: int = 200                    # replikasi per sel x skenario (analisis utama)
    n_reps_sweep: int = 100              # replikasi per titik pada analisis sensitivitas
    sweep_multipliers: tuple = (0.8, 1.0, 1.2, 1.4, 1.6)
    min_plausible_s: float = 1.0         # waktu layanan < ini dianggap tidak masuk akal fisik
    gof_alpha: float = 0.05
    gof_boot: int = 200                  # replikasi bootstrap parametrik untuk uji KS
    service_model: str = "auto"          # auto | parametric | empirical
    warmup_s: float = 0.0                # 0 untuk simulasi terminating
    wait_threshold_s: float = 60.0       # ambang "menunggu lama"
    # jumlah jalur per sesi: (Karcis, RFID). ASUMSI: tidak ada di CSV, wajib dikonfirmasi.
    lanes: dict = field(default_factory=lambda: {1: (1, 1), 2: (1, 1), 3: (2, 1)})
    # override laju kedatangan (kendaraan/jam) per sel, mis. {"Selasa-S1": 130}
    arrivals_per_hour: dict = field(default_factory=dict)
    # kendaraan yang sudah antre saat t=0 per sel, mis. {"Selasa-S3": 10}
    initial_queue: dict = field(default_factory=dict)

    def apply_overrides(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        for k, v in d.items():
            if k == "lanes":
                self.lanes = {int(s): (int(a), int(b)) for s, (a, b) in v.items()}
            elif k in ("arrivals_per_hour", "initial_queue"):
                setattr(self, k, dict(v))
            elif k == "sweep_multipliers":
                self.sweep_multipliers = tuple(float(x) for x in v)
            elif hasattr(self, k):
                setattr(self, k, v)
            else:
                raise KeyError(f"Kunci konfigurasi tidak dikenal: {k}")


def spawn(seed: int, *key: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(entropy=seed, spawn_key=tuple(int(k) for k in key))


def log(msg: str) -> None:
    print(msg, flush=True)


# =============================================================================
# 1. Pembacaan dan validasi data
# =============================================================================
DAY_RE = re.compile(r"^(Senin|Selasa|Rabu|Kamis|Jumat|Sabtu|Minggu),\s*(\d{1,2}/\d{1,2}/\d{4})\s*$")
SES_RE = re.compile(r"^Sesi\s*(\d+)\s*\((\d{1,2})[.:](\d{2})\s*-\s*(\d{1,2})[.:](\d{2})\)\s*$")


@dataclass
class Cell:
    day: str
    date: str
    session: int
    window_s: float
    raw: dict        # lane -> nilai numerik apa adanya (urutan baris dipertahankan)
    x: dict          # lane -> nilai valid (dipakai pemodelan)
    excluded: dict   # lane -> nilai yang dikeluarkan (tidak masuk akal fisik)

    @property
    def key(self) -> str:
        return f"{self.day}-S{self.session}"


def load_cells(path: str, min_plausible_s: float) -> list:
    """Parse CSV berheader tiga baris (hari / sesi / jenis gerbang)."""
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    h0 = [str(v).strip() for v in raw.iloc[0]]
    h1 = [str(v).strip() for v in raw.iloc[1]]
    h2 = [str(v).strip() for v in raw.iloc[2]]
    body = raw.iloc[3:].reset_index(drop=True)

    day = date = session = window = None
    store: dict = {}
    order: list = []
    for c in range(raw.shape[1]):
        m = DAY_RE.match(h0[c])
        if m:
            day, date = m.group(1), m.group(2)
        m = SES_RE.match(h1[c])
        if m:
            session = int(m.group(1))
            start = int(m.group(2)) * 60 + int(m.group(3))
            end = int(m.group(4)) * 60 + int(m.group(5))
            window = float((end - start) * 60)
            if window <= 0:
                raise ValueError(f"Durasi sesi tidak valid pada kolom {c}: {h1[c]}")
        lane = h2[c]
        if lane not in LANE_TYPES:
            continue
        if day is None or session is None:
            raise ValueError(f"Kolom {c} punya jenis gerbang tetapi hari/sesi belum terbaca")
        col = body[c].astype(str).str.strip()
        col = col[col != ""]
        vals = pd.to_numeric(col, errors="coerce")
        if vals.isna().any():
            bad = list(col[vals.isna()].head(5))
            raise ValueError(f"Nilai non-numerik pada kolom {c} ({day} S{session} {lane}): {bad}")
        v = vals.to_numpy(float)
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Nilai tak hingga/NaN pada kolom {c}")
        key = (day, date, session, window)
        if key not in store:
            store[key] = {}
            order.append(key)
        if lane in store[key]:
            raise ValueError(f"Duplikasi kolom untuk {day} S{session} {lane}")
        store[key][lane] = v

    cells = []
    for key in order:
        d, dt, s, w = key
        lanes = store[key]
        if set(lanes) != set(LANE_TYPES):
            raise ValueError(f"Sel {d} S{s} tidak punya kedua jenis gerbang: {list(lanes)}")
        xs, ex = {}, {}
        for ln, v in lanes.items():
            ok = (v >= min_plausible_s)
            xs[ln], ex[ln] = v[ok], v[~ok]
        cells.append(Cell(d, dt, s, w, dict(lanes), xs, ex))
    if not cells:
        raise ValueError("Tidak ada sel data yang terbaca")
    return cells


def describe_data(cells: list) -> pd.DataFrame:
    rows = []
    for cell in cells:
        for ln in LANE_TYPES:
            x = cell.x[ln]
            n = len(x)
            q1, med, q3 = np.percentile(x, [25, 50, 75])
            iqr = q3 - q1
            r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if n > 3 else np.nan
            busy = float(x.sum())
            rows.append(dict(
                sel=cell.key, hari=cell.day, tanggal=cell.date, sesi=cell.session,
                gerbang=ln, durasi_sesi_s=cell.window_s,
                n_mentah=len(cell.raw[ln]), n_dikeluarkan=len(cell.excluded[ln]),
                nilai_dikeluarkan=";".join(f"{v:g}" for v in cell.excluded[ln]),
                n=n, rata2=x.mean(), sd=x.std(ddof=1), cv=x.std(ddof=1) / x.mean(),
                min=x.min(), q1=q1, median=med, q3=q3, maks=x.max(),
                skewness=float(stats.skew(x)),
                n_outlier_tukey=int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()),
                lag1_autokorelasi=r1, batas_lag1_95=1.96 / math.sqrt(n),
                total_waktu_layanan_s=busy,
                utilisasi_1_jalur=busy / cell.window_s,
                jalur_minimum=int(math.ceil(busy / cell.window_s - 1e-9)),
            ))
    return pd.DataFrame(rows)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def statistical_tests(cells: list) -> pd.DataFrame:
    """Uji non-parametrik. Koreksi Holm per keluarga uji."""
    rows = []
    # (a) Karcis vs RFID dalam setiap sel
    fam = []
    for cell in cells:
        a, b = cell.x["Karcis"], cell.x["RFID"]
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        ks = stats.ks_2samp(a, b)
        fam.append(dict(keluarga="Karcis vs RFID (per sel)", pembanding=cell.key,
                        n_a=len(a), n_b=len(b), median_a=np.median(a), median_b=np.median(b),
                        rata2_a=a.mean(), rata2_b=b.mean(),
                        uji="Mann-Whitney U", statistik=u.statistic, p=u.pvalue,
                        p_ks=ks.pvalue))
    adj = holm([r["p"] for r in fam])
    for r, ap in zip(fam, adj):
        r["p_holm"] = ap
        rows.append(r)
    # (b) Selasa vs Rabu untuk sesi dan gerbang yang sama
    fam = []
    by = {(c.day, c.session): c for c in cells}
    days = sorted({c.day for c in cells}, key=lambda d: [c.day for c in cells].index(d))
    if len(days) == 2:
        d1, d2 = days
        for s in sorted({c.session for c in cells}):
            for ln in LANE_TYPES:
                if (d1, s) in by and (d2, s) in by:
                    a, b = by[(d1, s)].x[ln], by[(d2, s)].x[ln]
                    u = stats.mannwhitneyu(a, b, alternative="two-sided")
                    ks = stats.ks_2samp(a, b)
                    fam.append(dict(keluarga="Hari A vs Hari B (sesi dan gerbang sama)",
                                    pembanding=f"{d1} vs {d2} S{s} {ln}",
                                    n_a=len(a), n_b=len(b), median_a=np.median(a),
                                    median_b=np.median(b), rata2_a=a.mean(), rata2_b=b.mean(),
                                    uji="Mann-Whitney U", statistik=u.statistic, p=u.pvalue,
                                    p_ks=ks.pvalue))
        adj = holm([r["p"] for r in fam])
        for r, ap in zip(fam, adj):
            r["p_holm"] = ap
            rows.append(r)
    # (c) Antar sesi dalam hari dan gerbang yang sama (Kruskal-Wallis)
    fam = []
    for d in days:
        for ln in LANE_TYPES:
            groups = [c.x[ln] for c in cells if c.day == d]
            if len(groups) >= 2:
                h = stats.kruskal(*groups)
                fam.append(dict(keluarga="Antar sesi (per hari dan gerbang)",
                                pembanding=f"{d} {ln}", n_a=sum(len(g) for g in groups),
                                n_b=np.nan, median_a=np.nan, median_b=np.nan,
                                rata2_a=np.nan, rata2_b=np.nan, uji="Kruskal-Wallis",
                                statistik=h.statistic, p=h.pvalue, p_ks=np.nan))
    if fam:
        adj = holm([r["p"] for r in fam])
        for r, ap in zip(fam, adj):
            r["p_holm"] = ap
            rows.append(r)
    return pd.DataFrame(rows)


# =============================================================================
# 2. Pemodelan input: fitting distribusi + sampler
# =============================================================================
class Sampler:
    """Pembangkit waktu layanan lewat inverse-CDF (diperlukan untuk CRN)."""

    def __init__(self, kind: str, name: str, x=None, params=None):
        self.kind, self.name = kind, name
        self.x = None if x is None else np.sort(np.asarray(x, float))
        self.params = None if params is None else tuple(float(p) for p in params)
        if kind == "empirical":
            if self.x is None or len(self.x) == 0:
                raise ValueError("Sampler empiris butuh data")
            self.mean = float(self.x.mean())
            self.m2 = float((self.x ** 2).mean())
        elif kind == "parametric":
            self.dist = CANDIDATES[name]
            m, v = self.dist.stats(*self.params, moments="mv")
            self.mean = float(m)
            self.m2 = float(v + m * m)
        else:
            raise ValueError(kind)

    def ppf(self, u) -> np.ndarray:
        u = np.clip(np.asarray(u, float), 1e-12, 1 - 1e-12)
        if self.kind == "empirical":
            idx = np.minimum((u * len(self.x)).astype(int), len(self.x) - 1)
            return self.x[idx]
        return self.dist.ppf(u, *self.params)

    def to_dict(self) -> dict:
        return dict(kind=self.kind, name=self.name, params=self.params,
                    x=None if self.x is None else self.x.tolist())

    @staticmethod
    def from_dict(d: dict) -> "Sampler":
        return Sampler(d["kind"], d["name"], x=d.get("x"), params=d.get("params"))


def _fit_one(dist, x):
    params = dist.fit(x, floc=0)
    ll = float(np.sum(dist.logpdf(x, *params)))
    k = len(params) - 1  # loc dipatok 0
    return params, ll, k


def _ks_stat(dist, params, x) -> float:
    return float(stats.kstest(x, dist.cdf, args=params).statistic)


def ks_bootstrap_p(dist, params, x, B: int, rng) -> float:
    """Uji KS dengan parameter diestimasi: p-value lewat bootstrap parametrik (Lilliefors)."""
    n = len(x)
    d_obs = _ks_stat(dist, params, x)
    count, done = 0, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(B):
            xs = dist.rvs(*params, size=n, random_state=rng)
            try:
                p2 = dist.fit(xs, floc=0)
                d2 = _ks_stat(dist, p2, xs)
            except Exception:
                continue
            done += 1
            count += d2 >= d_obs
    return (1 + count) / (1 + done) if done else np.nan


def fit_input_model(x: np.ndarray, cfg: Config, rng) -> dict:
    n = len(x)
    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, dist in CANDIDATES.items():
            try:
                params, ll, k = _fit_one(dist, x)
            except Exception:
                continue
            if not np.isfinite(ll) or not all(np.isfinite(params)):
                continue
            fits.append(dict(model=name, params=tuple(float(p) for p in params), loglik=ll, k=k,
                             aic=2 * k - 2 * ll, bic=k * math.log(n) - 2 * ll,
                             ks_D=_ks_stat(dist, params, x), boot_p=np.nan))
    fits.sort(key=lambda f: f["aic"])

    selected, reason = None, ""
    if cfg.service_model == "empirical":
        reason = "dipaksa empiris (konfigurasi)"
    elif cfg.service_model == "parametric":
        selected = fits[0]
        selected["boot_p"] = ks_bootstrap_p(CANDIDATES[selected["model"]], selected["params"],
                                            x, cfg.gof_boot, rng)
        reason = "AIC terkecil (dipaksa parametrik oleh konfigurasi)"
    else:
        for f in fits:
            f["boot_p"] = ks_bootstrap_p(CANDIDATES[f["model"]], f["params"], x, cfg.gof_boot, rng)
            if f["boot_p"] >= cfg.gof_alpha:
                selected = f
                reason = f"AIC terkecil di antara kandidat yang lolos KS bootstrap (alpha={cfg.gof_alpha})"
                break
        if selected is None:
            reason = "tidak ada kandidat parametrik lolos KS bootstrap: dipakai distribusi empiris"

    if selected is None:
        sampler = Sampler("empirical", "empirical", x=x)
    else:
        sampler = Sampler("parametric", selected["model"], x=x, params=selected["params"])
    for i, f in enumerate(fits):
        f["peringkat_aic"] = i + 1
        f["dipilih"] = selected is not None and f is selected
    return dict(sampler=sampler, fits=fits, reason=reason, best=fits[0] if fits else None)


def fit_all(cells: list, cfg: Config) -> dict:
    models = {}
    for ci, cell in enumerate(cells):
        for li, ln in enumerate(LANE_TYPES):
            t0 = time.time()
            rng = np.random.default_rng(spawn(cfg.seed, 900, ci, li))
            res = fit_input_model(cell.x[ln], cfg, rng)
            models[(cell.key, ln)] = res
            s = res["sampler"]
            log(f"  fit {cell.key:>10s} {ln:6s} n={len(cell.x[ln]):3d} -> {s.name:12s} "
                f"(mean model {s.mean:6.2f} vs data {cell.x[ln].mean():6.2f}) [{time.time()-t0:4.1f}s]")
    return models


def fits_tables(cells: list, models: dict) -> tuple:
    fit_rows, sel_rows = [], []
    for cell in cells:
        for ln in LANE_TYPES:
            res = models[(cell.key, ln)]
            for f in res["fits"]:
                fit_rows.append(dict(sel=cell.key, gerbang=ln, n=len(cell.x[ln]),
                                     model=f["model"], parameter=json.dumps([round(p, 6) for p in f["params"]]),
                                     loglik=f["loglik"], k=f["k"], aic=f["aic"], bic=f["bic"],
                                     ks_D=f["ks_D"], ks_boot_p=f["boot_p"],
                                     peringkat_aic=f["peringkat_aic"], dipilih=f["dipilih"]))
            s = res["sampler"]
            x = cell.x[ln]
            sel_rows.append(dict(sel=cell.key, gerbang=ln, n=len(x), model_dipilih=s.name,
                                 jenis=s.kind,
                                 parameter="" if s.params is None else json.dumps([round(p, 6) for p in s.params]),
                                 alasan=res["reason"], rata2_data=x.mean(), rata2_model=s.mean,
                                 selisih_rata2_persen=100 * (s.mean - x.mean()) / x.mean(),
                                 sd_data=x.std(ddof=1),
                                 sd_model=math.sqrt(max(s.m2 - s.mean ** 2, 0.0))))
    return pd.DataFrame(fit_rows), pd.DataFrame(sel_rows)


def save_models(models: dict, path: Path) -> None:
    d = {f"{k[0]}|{k[1]}": v["sampler"].to_dict() | dict(
        best_aic=dict(model=v["best"]["model"], params=v["best"]["params"]) if v["best"] else None)
        for k, v in models.items()}
    path.write_text(json.dumps(d), encoding="utf-8")


def load_models(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for k, v in d.items():
        cell, ln = k.split("|")
        out[(cell, ln)] = dict(sampler=Sampler.from_dict(v), best=None, fits=[], reason="")
    return out


# =============================================================================
# 3. Mesin simulasi SimPy
# =============================================================================
@dataclass
class Inputs:
    arrivals: np.ndarray
    u_mode: np.ndarray
    u_serv: np.ndarray


@dataclass
class VehicleLog:
    arr: np.ndarray
    start: np.ndarray
    end: np.ndarray
    svc: np.ndarray
    is_rfid: np.ndarray
    lane: np.ndarray


def draw_inputs(rate_per_s: float, T: float, n0: int, ss: np.random.SeedSequence) -> Inputs:
    """Proses Poisson homogen pada [0,T]: N ~ Poisson(lambda*T), waktu = urutan statistik uniform."""
    rng = np.random.default_rng(ss)
    n = int(rng.poisson(rate_per_s * T))
    arr = np.sort(rng.uniform(0.0, T, n))
    if n0 > 0:
        arr = np.concatenate([np.zeros(n0), arr])
    N = len(arr)
    return Inputs(arr, rng.random(N), rng.random(N))


def simulate(inp: Inputs, lanes: dict, p_rfid: float, samplers: dict) -> VehicleLog:
    N = len(inp.arrivals)
    is_rfid = inp.u_mode < p_rfid          # p=1 -> semua True, p=0 -> semua False
    svc = np.empty(N)
    for mode, mask in (("RFID", is_rfid), ("Karcis", ~is_rfid)):
        if mask.any():
            if lanes[mode] <= 0:
                raise ValueError(f"Ada kendaraan bertipe {mode} tetapi jumlah jalur {mode} = 0")
            svc[mask] = samplers[mode].ppf(inp.u_serv[mask])

    env = simpy.Environment()
    pool = {m: [simpy.Resource(env, capacity=1) for _ in range(lanes[m])] for m in LANE_TYPES}
    arr = np.full(N, np.nan)
    start = np.full(N, np.nan)
    end = np.full(N, np.nan)
    lane_idx = np.full(N, -1, dtype=int)

    def vehicle(i: int):
        arr[i] = env.now
        mode = "RFID" if is_rfid[i] else "Karcis"
        lst = pool[mode]
        # join-the-shortest-queue; min() mengembalikan indeks terendah saat seri
        j = min(range(len(lst)), key=lambda k: len(lst[k].queue) + lst[k].count)
        lane_idx[i] = j
        with lst[j].request() as req:      # request dibuat sinkron: status jalur langsung terbarui
            yield req
            start[i] = env.now
            yield env.timeout(svc[i])
            end[i] = env.now

    def arrivals():
        for i in range(N):
            yield env.timeout(max(0.0, float(inp.arrivals[i]) - env.now))
            env.process(vehicle(i))

    env.process(arrivals())
    env.run()                               # jalan sampai sistem kosong (drain)
    if np.isnan(end).any():
        raise RuntimeError("Ada kendaraan yang tidak selesai dilayani (kesalahan model)")
    return VehicleLog(arr, start, end, svc, is_rfid, lane_idx)


def _overlap(a, b, lo, hi):
    return np.clip(np.minimum(b, hi) - np.maximum(a, lo), 0.0, None)


def _max_queue(arr, start, lo) -> int:
    q = start > arr + 1e-12                  # hanya yang benar-benar menunggu
    a, s = arr[q], start[q]
    if len(a) == 0:
        return 0
    t = np.concatenate([a, s])
    d = np.concatenate([np.ones(len(a)), -np.ones(len(s))])
    order = np.lexsort((d, t))               # pada waktu sama, keluar-antrian diproses dulu
    tt, cs = t[order], np.cumsum(d[order])
    idx = int(np.searchsorted(tt, lo, side="right"))
    base = cs[idx - 1] if idx > 0 else 0
    cand = cs[idx:].max() if idx < len(cs) else 0
    return int(max(base, cand))


def compute_metrics(lg: VehicleLog, lanes: dict, T: float, warmup: float, thr: float) -> dict:
    out = {}
    span = T - warmup
    for g in GROUPS:
        if g == "Semua":
            gm = np.ones(len(lg.arr), bool)
            c = lanes["Karcis"] + lanes["RFID"]
        elif g == "RFID":
            gm, c = lg.is_rfid.copy(), lanes["RFID"]
        else:
            gm, c = ~lg.is_rfid, lanes["Karcis"]
        sel = gm & (lg.arr >= warmup)
        r = {m: np.nan for m in METRICS}
        if sel.any():
            wq = lg.start[sel] - lg.arr[sel]
            w = lg.end[sel] - lg.arr[sel]
            if c > 0:
                r["load"] = float(lg.svc[sel].sum()) / (c * span)   # beban tawaran: total layanan kedatangan / kapasitas
            r.update(Wq_mean=wq.mean(), Wq_p95=np.percentile(wq, 95), Wq_max=wq.max(),
                     P_wait_gt0=(wq > 1e-9).mean(), P_wait_gt_thr=(wq > thr).mean(),
                     W_mean=w.mean(), W_p95=np.percentile(w, 95), n_arrivals=float(sel.sum()))
        if gm.any():
            a, s, e = lg.arr[gm], lg.start[gm], lg.end[gm]
            r["Lq_avg"] = _overlap(a, s, warmup, T).sum() / span
            r["Lq_max"] = float(_max_queue(a, s, warmup))
            r["served"] = float(((e >= warmup) & (e <= T)).sum())
            r["overtime_s"] = float(max(0.0, e.max() - T))
            if c > 0:
                r["util"] = _overlap(s, e, warmup, T).sum() / (c * span)
        out[g] = r
    return out


# =============================================================================
# 4. Skenario, replikasi, agregasi
# =============================================================================
@dataclass
class CellParams:
    key: str
    session: int
    T: float
    lanes_k: int
    lanes_r: int
    rate_per_hour: float
    rate_source: str
    p_rfid: float
    n0: int
    n_karcis: int
    n_rfid: int


def build_parameters(cells: list, cfg: Config) -> list:
    out = []
    for cell in cells:
        nk, nr = len(cell.x["Karcis"]), len(cell.x["RFID"])
        implied = (nk + nr) * 3600.0 / cell.window_s
        if cell.key in cfg.arrivals_per_hour:
            lam, src = float(cfg.arrivals_per_hour[cell.key]), "override pengguna"
        else:
            lam, src = implied, "turunan dari jumlah observasi (batas bawah, bukan data kedatangan)"
        if cell.session not in cfg.lanes:
            raise KeyError(f"Jumlah jalur untuk sesi {cell.session} belum dikonfigurasi")
        ck, cr = cfg.lanes[cell.session]
        out.append(CellParams(cell.key, cell.session, cell.window_s, ck, cr, lam, src,
                              nr / (nk + nr), int(cfg.initial_queue.get(cell.key, 0)), nk, nr))
    return out


def scenarios_for(p: CellParams) -> dict:
    tot = p.lanes_k + p.lanes_r
    return {
        "As-Is": ({"Karcis": p.lanes_k, "RFID": p.lanes_r}, p.p_rfid),
        "Full RFID": ({"Karcis": 0, "RFID": tot}, 1.0),
        "Full Karcis": ({"Karcis": tot, "RFID": 0}, 0.0),
    }


def run_cell(ci: int, p: CellParams, samplers: dict, cfg: Config, mult: float, reps: int) -> pd.DataFrame:
    rows = []
    scen = scenarios_for(p)
    rate = p.rate_per_hour * mult / 3600.0
    for r in range(reps):
        inp = draw_inputs(rate, p.T, p.n0, spawn(cfg.seed, ci, r))   # CRN: sama untuk semua skenario
        for sname, (lanes, p_rfid) in scen.items():
            lg = simulate(inp, lanes, p_rfid, samplers)
            met = compute_metrics(lg, lanes, p.T, cfg.warmup_s, cfg.wait_threshold_s)
            for g, m in met.items():
                rows.append(dict(sel=p.key, skenario=sname, mult=mult, rep=r, grup=g, **m))
    return pd.DataFrame(rows)


def t_ci(a, conf: float = 0.95) -> tuple:
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n == 0:
        return np.nan, np.nan, 0
    if n == 1:
        return float(a[0]), np.nan, 1
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * a.std(ddof=1) / math.sqrt(n)
    return float(a.mean()), float(h), n


def summarize(df: pd.DataFrame, by: list) -> pd.DataFrame:
    rows = []
    for key, sub in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["n_rep"] = int(sub["rep"].nunique())
        for m in METRICS:
            mean, h, _ = t_ci(sub[m].to_numpy())
            row[f"{m}_mean"], row[f"{m}_ci95"] = mean, h
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(df: pd.DataFrame, metrics=("Wq_mean", "Wq_p95", "W_mean", "Lq_avg")) -> pd.DataFrame:
    rows = []
    pairs = [("Full RFID", "As-Is"), ("Full Karcis", "As-Is"), ("Full RFID", "Full Karcis")]
    d = df[df["grup"] == "Semua"]
    for (sel, mult), sub in d.groupby(["sel", "mult"], sort=False):
        piv = {m: sub.pivot(index="rep", columns="skenario", values=m) for m in metrics}
        for a, b in pairs:
            for m in metrics:
                diff = (piv[m][a] - piv[m][b]).to_numpy()
                mean, h, n = t_ci(diff)
                rows.append(dict(sel=sel, mult=mult, metrik=m, perbandingan=f"{a} - {b}",
                                 n_rep=n, selisih_rata2=mean, ci95=h,
                                 signifikan=bool(np.isfinite(h) and abs(mean) > h),
                                 proporsi_rep_a_lebih_kecil=float((diff < 0).mean())))
    return pd.DataFrame(rows)


def calibration_check(summary: pd.DataFrame, params: list, cells: list) -> pd.DataFrame:
    """Konsistensi kalibrasi: beban tawaran simulasi (As-Is, pengali 1) vs beban implisit dari data.

    Beban data = jumlah waktu layanan teramati / (jalur x durasi). Beban simulasi = total waktu layanan
    kedatangan simulasi / (jalur x durasi). Utilisasi dalam jendela sedikit lebih kecil dari beban karena
    pekerjaan yang jatuh setelah T tidak dihitung, sehingga yang dibandingkan adalah beban."""
    rows = []
    cmap = {c.key: c for c in cells}
    for p in params:
        cell = cmap[p.key]
        for ln, c in (("Karcis", p.lanes_k), ("RFID", p.lanes_r)):
            implied = cell.x[ln].sum() / (c * p.T)
            s = summary[(summary["sel"] == p.key) & (summary["skenario"] == "As-Is") &
                        (summary["mult"] == 1.0) & (summary["grup"] == ln)]
            if s.empty:
                continue
            s = s.iloc[0]
            nrep = int(s["n_rep"])
            h99 = s["load_ci95"] * stats.t.ppf(0.995, nrep - 1) / stats.t.ppf(0.975, nrep - 1)
            lo, hi = s["load_mean"] - h99, s["load_mean"] + h99     # CI 99%: ada 12 pemeriksaan sekaligus
            rows.append(dict(sel=p.key, gerbang=ln, jalur=c,
                             beban_data=implied, beban_sim=s["load_mean"], ci_lo=lo, ci_hi=hi,
                             selisih_persen=100 * (s["load_mean"] - implied) / implied,
                             n_data=len(cell.x[ln]), n_sim_rata2=s["n_arrivals_mean"],
                             util_sim_dalam_jendela=s["util_mean"],
                             beban_data_dalam_ci99=bool(lo <= implied <= hi)))
    return pd.DataFrame(rows)


# =============================================================================
# 5. Verifikasi mesin simulasi
# =============================================================================
def _check(rows, nama, harapan, sub_rata2, h, keterangan=""):
    lo, hi = sub_rata2 - h, sub_rata2 + h
    rows.append(dict(uji=nama, harapan=harapan, teramati=sub_rata2, ci_lo=lo, ci_hi=hi,
                     galat_relatif_persen=100 * (sub_rata2 - harapan) / harapan if harapan else np.nan,
                     lulus=bool(lo <= harapan <= hi), keterangan=keterangan))


def _steady_runs(sampler: Sampler, lam: float, T: float, warm: float, reps: int, seed: int, tag: int):
    wq, lq, ut, w_ = [], [], [], []
    lanes = {"Karcis": 1, "RFID": 0}
    for r in range(reps):
        inp = draw_inputs(lam, T, 0, spawn(seed, 800 + tag, r))
        lg = simulate(inp, lanes, 0.0, {"Karcis": sampler, "RFID": sampler})
        m = compute_metrics(lg, lanes, T, warm, 60.0)["Semua"]
        wq.append(m["Wq_mean"]); lq.append(m["Lq_avg"]); ut.append(m["util"]); w_.append(m["W_mean"])
    return np.array(wq), np.array(lq), np.array(ut), np.array(w_)


def verify_engine(cells: list, cfg: Config, reps: int = 100, T: float = 100000.0, warm: float = 10000.0) -> pd.DataFrame:
    rows = []
    # (1) M/M/1
    lam, mu = 0.05, 0.07
    rho = lam / mu
    s_exp = Sampler("parametric", "expon", params=(0.0, 1.0 / mu))
    wq, lq, ut, _ = _steady_runs(s_exp, lam, T, warm, reps, cfg.seed, 1)
    for nm, exp_, arr_ in (("M/M/1: Wq = rho/(mu-lambda)", rho / (mu - lam), wq),
                           ("M/M/1: Lq = rho^2/(1-rho)", rho ** 2 / (1 - rho), lq),
                           ("M/M/1: utilisasi = rho", rho, ut)):
        m, h, _ = t_ci(arr_, CONF_V)
        _check(rows, nm, exp_, m, h, f"lambda={lam}, mu={mu}, T={T:g}, warmup={warm:g}, reps={reps}, CI 99%")
    # (2) Hukum Little pada jalannya M/M/1: Lq = lambda_efektif * Wq
    m_lq, _, _ = t_ci(lq)
    m_wq, _, _ = t_ci(wq)
    lam_eff = lam
    rel = abs(m_lq - lam_eff * m_wq) / m_lq
    rows.append(dict(uji="Hukum Little: Lq = lambda x Wq", harapan=lam_eff * m_wq, teramati=m_lq,
                     ci_lo=np.nan, ci_hi=np.nan, galat_relatif_persen=100 * rel,
                     lulus=bool(rel < 0.05), keterangan="toleransi galat relatif 5%"))
    # (3) M/G/1 (Pollaczek-Khinchine) dengan distribusi empiris data nyata
    cell = max(cells, key=lambda c: len(c.x["Karcis"]))
    s_emp = Sampler("empirical", "empirical", x=cell.x["Karcis"])
    rho2 = 0.70
    lam2 = rho2 / s_emp.mean
    pk = lam2 * s_emp.m2 / (2 * (1 - rho2))
    wq2, lq2, ut2, _ = _steady_runs(s_emp, lam2, T, warm, reps, cfg.seed, 2)
    m, h, _ = t_ci(wq2, CONF_V)
    _check(rows, "M/G/1 (PK): Wq = lambda E[S^2] / (2(1-rho))", pk, m, h,
           f"S empiris {cell.key} Karcis, rho=0.70, T={T:g}, reps={reps}, CI 99%")
    m, h, _ = t_ci(ut2, CONF_V)
    _check(rows, "M/G/1: utilisasi = rho", rho2, m, h, "CI 99%")

    # (4) Invarian logis pada simulasi nyata (2 jalur Karcis + 1 RFID, beban tinggi)
    s_k = Sampler("empirical", "empirical", x=cell.x["Karcis"])
    s_r = Sampler("empirical", "empirical", x=cell.x["RFID"])
    lanes = {"Karcis": 2, "RFID": 2}
    inp = draw_inputs(0.30, 3600.0, 15, spawn(cfg.seed, 777, 0))
    lg = simulate(inp, lanes, 0.4, {"Karcis": s_k, "RFID": s_r})
    ok_order = bool(np.all(lg.arr <= lg.start + 1e-9) and np.all(lg.start <= lg.end + 1e-9))
    ok_svc = bool(np.allclose(lg.end - lg.start, lg.svc, atol=1e-6))
    ok_nolap, ok_fifo = True, True
    for mode_rfid in (False, True):
        for j in range(lanes["RFID" if mode_rfid else "Karcis"]):
            idx = np.where((lg.is_rfid == mode_rfid) & (lg.lane == j))[0]
            if len(idx) < 2:
                continue
            o = idx[np.argsort(lg.start[idx], kind="stable")]
            ok_nolap &= bool(np.all(lg.start[o][1:] >= lg.end[o][:-1] - 1e-9))
            o2 = idx[np.argsort(lg.arr[idx], kind="stable")]
            ok_fifo &= bool(np.all(np.diff(lg.start[o2]) >= -1e-9))
    for nm, ok, ket in (("Invarian: arrival <= start <= end", ok_order, f"N={len(lg.arr)}"),
                        ("Invarian: end - start = waktu layanan terambil", ok_svc, ""),
                        ("Invarian: tidak ada dua layanan bertumpuk pada satu jalur", ok_nolap, ""),
                        ("Invarian: disiplin FIFO per jalur", ok_fifo, ""),
                        ("Konservasi: semua kendaraan terlayani", bool(np.isfinite(lg.end).all()), "")):
        rows.append(dict(uji=nm, harapan=1, teramati=int(ok), ci_lo=np.nan, ci_hi=np.nan,
                         galat_relatif_persen=np.nan, lulus=ok, keterangan=ket))

    # (4b) Akuntansi waktu sibuk: sum(overlap layanan) harus sama dengan sum(waktu layanan) (identitas deterministik)
    busy_all = float(_overlap(lg.start, lg.end, 0.0, float(lg.end.max()) + 1.0).sum())
    ok_busy = bool(abs(busy_all - float(lg.svc.sum())) < 1e-6 * max(1.0, busy_all))
    rows.append(dict(uji="Akuntansi: total waktu sibuk = total waktu layanan", harapan=float(lg.svc.sum()),
                     teramati=busy_all, ci_lo=np.nan, ci_hi=np.nan, galat_relatif_persen=np.nan,
                     lulus=ok_busy, keterangan="identitas deterministik"))
    # (4c) Sampler tidak bias: rata-rata ppf(U) = rata-rata analitik (eksponensial dan empiris)
    for nm, smp in (("eksponensial", s_exp), ("empiris " + cell.key + " Karcis", s_emp)):
        us = np.random.default_rng(spawn(cfg.seed, 790, 0)).random(2_000_000)
        draws = smp.ppf(us)
        m_, h_ = float(draws.mean()), float(stats.t.ppf(0.5 + CONF_V / 2, len(draws) - 1) * draws.std(ddof=1) / math.sqrt(len(draws)))
        _check(rows, f"Sampler: E[S] sampel = E[S] analitik ({nm})", smp.mean, m_, h_, "2 juta tarikan, CI 99%")

    # (5) Determinisme: seed sama -> hasil identik
    def once():
        i2 = draw_inputs(0.10, 3600.0, 0, spawn(cfg.seed, 778, 0))
        l2 = simulate(i2, {"Karcis": 2, "RFID": 1}, 0.35, {"Karcis": s_k, "RFID": s_r})
        return l2.start.copy(), l2.end.copy()
    a, b = once(), once()
    det = bool(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
    rows.append(dict(uji="Determinisme: seed sama menghasilkan jejak identik", harapan=1, teramati=int(det),
                     ci_lo=np.nan, ci_hi=np.nan, galat_relatif_persen=np.nan, lulus=det, keterangan=""))

    # (6) CRN: skenario berbeda memakai aliran kedatangan dan uniform yang sama
    i3 = draw_inputs(0.10, 3600.0, 0, spawn(cfg.seed, 779, 0))
    i3b = draw_inputs(0.10, 3600.0, 0, spawn(cfg.seed, 779, 0))
    crn = bool(np.array_equal(i3.arrivals, i3b.arrivals) and np.array_equal(i3.u_mode, i3b.u_mode)
               and np.array_equal(i3.u_serv, i3b.u_serv))
    rows.append(dict(uji="CRN: input acak identik antar skenario", harapan=1, teramati=int(crn),
                     ci_lo=np.nan, ci_hi=np.nan, galat_relatif_persen=np.nan, lulus=crn, keterangan=""))

    # (7) Proses Poisson: rata-rata jumlah kedatangan = lambda T
    counts = [len(draw_inputs(0.05, 3600.0, 0, spawn(cfg.seed, 780, r)).arrivals) for r in range(400)]
    m, h, _ = t_ci(counts, CONF_V)
    _check(rows, "Kedatangan: E[N] = lambda T", 0.05 * 3600.0, m, h, "400 replikasi, CI 99%")
    return pd.DataFrame(rows)


# =============================================================================
# 6. Grafik
# =============================================================================
def plot_fit(cells: list, models: dict, out: Path) -> None:
    fig, axes = plt.subplots(len(cells), 2, figsize=(11, 2.6 * len(cells)))
    for i, cell in enumerate(cells):
        for j, ln in enumerate(LANE_TYPES):
            ax = axes[i, j]
            x = cell.x[ln]
            s = models[(cell.key, ln)]["sampler"]
            ax.hist(x, bins=min(25, max(8, int(math.sqrt(len(x))) + 2)), density=True,
                    color="#9ecae1", edgecolor="white")
            grid = np.linspace(max(x.min() * 0.8, 0.01), x.max() * 1.1, 300)
            if s.kind == "parametric":
                ax.plot(grid, s.dist.pdf(grid, *s.params), color="#08519c", lw=2)
            ax.set_title(f"{cell.key} {ln}: n={len(x)}, model={s.name}", fontsize=9)
            ax.set_xlabel("detik", fontsize=8)
            ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_qq(cells: list, models: dict, out: Path) -> None:
    fig, axes = plt.subplots(len(cells), 2, figsize=(9, 3.4 * len(cells)))
    for i, cell in enumerate(cells):
        for j, ln in enumerate(LANE_TYPES):
            ax = axes[i, j]
            x = np.sort(cell.x[ln])
            n = len(x)
            pp = (np.arange(1, n + 1) - 0.5) / n
            res = models[(cell.key, ln)]
            best = res.get("best")
            s = res["sampler"]
            if best is not None:
                d = CANDIDATES[best["model"]]
                th = d.ppf(pp, *best["params"])
                lab = f"kuantil {best['model']} (AIC terbaik)"
            else:
                th = s.ppf(pp)
                lab = f"kuantil {s.name}"
            ax.scatter(th, x, s=8, color="#08519c")
            lim = [min(th.min(), x.min()), max(th.max(), x.max())]
            ax.plot(lim, lim, color="#cb181d", lw=1)
            ax.set_title(f"{cell.key} {ln}", fontsize=9)
            ax.set_xlabel(lab, fontsize=8)
            ax.set_ylabel("kuantil data", fontsize=8)
            ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_scenarios(summary: pd.DataFrame, out: Path) -> None:
    d = summary[(summary["mult"] == 1.0) & (summary["grup"] == "Semua")]
    sels = list(dict.fromkeys(d["sel"]))
    scen = ["As-Is", "Full RFID", "Full Karcis"]
    cols = {"As-Is": "#4d4d4d", "Full RFID": "#2171b5", "Full Karcis": "#d94801"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (m, ttl) in zip(axes, (("Wq_mean", "Rata-rata waktu tunggu antrian (detik)"),
                                   ("Wq_p95", "Persentil 95 waktu tunggu (detik)"))):
        w = 0.26
        for k, sc in enumerate(scen):
            sub = d[d["skenario"] == sc].set_index("sel").loc[sels]
            ax.bar(np.arange(len(sels)) + (k - 1) * w, sub[f"{m}_mean"], w, yerr=sub[f"{m}_ci95"],
                   color=cols[sc], label=sc, capsize=2)
        ax.set_xticks(np.arange(len(sels)))
        ax.set_xticklabels(sels, rotation=30, ha="right", fontsize=8)
        ax.set_title(ttl, fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_sensitivity(summary: pd.DataFrame, out: Path) -> None:
    d = summary[summary["grup"] == "Semua"]
    sels = list(dict.fromkeys(d["sel"]))
    cols = {"As-Is": "#4d4d4d", "Full RFID": "#2171b5", "Full Karcis": "#d94801"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for ax, sel in zip(axes.ravel(), sels):
        for sc, c in cols.items():
            s = d[(d["sel"] == sel) & (d["skenario"] == sc)].sort_values("mult")
            ax.errorbar(s["mult"], s["Wq_mean_mean"], yerr=s["Wq_mean_ci95"], color=c, marker="o",
                        ms=3, capsize=2, label=sc)
        ax.set_title(sel, fontsize=9)
        ax.set_xlabel("pengali laju kedatangan", fontsize=8)
        ax.set_ylabel("Wq rata-rata (detik)", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# =============================================================================
# 7. Dokumen asumsi
# =============================================================================
ASSUMPTIONS_MD = """# Asumsi dan keterbatasan model

## Yang diturunkan langsung dari data
- Satuan waktu layanan adalah detik (angka 3 sampai 40 tidak masuk akal sebagai menit untuk proses keluar gerbang).
- Waktu layanan adalah durasi sejak kendaraan berada di posisi terdepan sampai keluar. Model memakai definisi yang sama.
- Durasi sesi dibaca dari label sesi (mis. 10.00 - 11.00 = 3600 s).
- Nilai di bawah `min_plausible_s` (default 1 detik) dikeluarkan dan dicatat di `01_validasi_data.csv`.

## Yang TIDAK ada di CSV dan harus dikonfirmasi (parameter di `00_parameter_model.csv` atau `--config`)
1. **Proses kedatangan.** CSV tidak memuat waktu kedatangan. Dipakai proses Poisson dengan laju turunan dari
   jumlah observasi per sesi. Ini batas bawah (data sudah dibersihkan dan jumlah selesai-dilayani, bukan kedatangan).
   Analisis sensitivitas laju (`07_sensitivitas_laju.csv`) disediakan untuk menutup ketidakpastian ini.
2. **Jumlah jalur per sesi.** Default Sesi 1 dan 2: 1 Karcis + 1 RFID, Sesi 3: 2 Karcis + 1 RFID. Konsisten dengan
   batas bawah dari data (total waktu layanan Karcis Selasa Sesi 3 melebihi 3600 s sehingga butuh minimal 2 jalur),
   tetapi tetap asumsi.
3. **Pemilihan tipe gerbang.** Independen antar kendaraan dengan peluang RFID = proporsi RFID pada data sel tersebut.
4. **Perilaku jalur.** Jalur sejenis memakai join-the-shortest-queue, FIFO, tanpa balking dan jockeying.
5. **Kondisi awal.** Sesi dimulai kosong (`initial_queue` = 0) kecuali diubah.
6. **Skenario Full RFID dan Full Karcis.** Jumlah jalur total tetap. Diasumsikan waktu layanan RFID (atau Karcis)
   yang teramati berlaku untuk seluruh populasi kendaraan.

## Catatan interpretasi
- Perbandingan teknologi yang adil adalah **Full RFID vs Full Karcis**: keduanya memakai jumlah jalur total yang sama
  dan sama-sama menyatukan beban pada jalur sejenis. Selisih terhadap As-Is mencampur efek teknologi dengan efek
  penyatuan antrian (pooling) karena pada As-Is kendaraan Karcis tidak boleh memakai jalur RFID dan sebaliknya.
- Distribusi layanan dibuat per sel (hari x sesi x gerbang) karena uji statistik (`04_uji_statistik.csv`)
  menunjukkan perbedaan antar hari dan antar sesi pada sebagian sel.
- Waktu layanan diasumsikan i.i.d. dalam sel. Bandingkan `lag1_autokorelasi` dengan `batas_lag1_95` di
  `01_validasi_data.csv`: pada sel yang melebihi batas, autokorelasi positif yang diabaikan membuat waktu tunggu
  simulasi cenderung sedikit terlalu rendah. Urutan baris pada CSV juga terputus oleh sel kosong.
- Distribusi empiris dipakai (resampling nilai teramati) bila tidak ada kandidat parametrik yang lolos uji KS
  bootstrap. Rata-rata dan momen kedua model sama persis dengan data.
- Utilisasi (`util`) diukur pada jendela [0, T] sehingga sedikit di bawah beban tawaran (`load`) bila antrian
  tersisa setelah T. `overtime_s` adalah lama pengosongan antrian setelah sesi berakhir.

## Keterbatasan validasi
- CSV tidak berisi data keluaran (panjang antrian atau waktu tunggu terukur), sehingga validasi keluaran terhadap
  sistem nyata tidak dapat dilakukan. Yang tersedia: verifikasi mesin (`08_verifikasi_mesin.csv`), validasi input
  (uji kecocokan distribusi) dan cek konsistensi kalibrasi (`09_cek_kalibrasi.csv`).
- Sel dengan sampel kecil (mis. RFID Sesi 1) memberi estimasi parameter yang kurang presisi.
"""


# =============================================================================
# 8. Orkestrasi
# =============================================================================
def r4(df: pd.DataFrame) -> pd.DataFrame:
    return df.round(4)


def stage_fit(cells, cfg, out: Path) -> dict:
    log("[fit] validasi data")
    dd = describe_data(cells)
    dd.to_csv(out / "01_validasi_data.csv", index=False)
    log(f"      sel={len(cells)}, total n valid={int(dd['n'].sum())}, dikeluarkan={int(dd['n_dikeluarkan'].sum())}")
    stat_df = statistical_tests(cells)
    r4(stat_df).to_csv(out / "04_uji_statistik.csv", index=False)
    log("[fit] fitting distribusi (bootstrap KS, bisa beberapa menit)")
    models = fit_all(cells, cfg)
    fit_df, sel_df = fits_tables(cells, models)
    r4(fit_df).to_csv(out / "02_fitting_distribusi.csv", index=False)
    r4(sel_df).to_csv(out / "03_model_input_terpilih.csv", index=False)
    save_models(models, out / "input_models.json")
    plot_fit(cells, models, out / "fig_fit_histogram.png")
    plot_qq(cells, models, out / "fig_fit_qq.png")
    return models


def stage_sim(cells, cfg, out: Path, models: dict) -> None:
    params = build_parameters(cells, cfg)
    pd.DataFrame([p.__dict__ for p in params]).round(4).to_csv(out / "00_parameter_model.csv", index=False)
    (out / "ASUMSI_DAN_KETERBATASAN.md").write_text(ASSUMPTIONS_MD, encoding="utf-8")
    t0 = time.time()
    log(f"[sim] analisis utama: {cfg.n_reps} replikasi x {len(params)} sel x 3 skenario")
    frames = []
    for ci, p in enumerate(params):
        smp = {ln: models[(p.key, ln)]["sampler"] for ln in LANE_TYPES}
        frames.append(run_cell(ci, p, smp, cfg, 1.0, cfg.n_reps))
        log(f"      {p.key} selesai [{time.time()-t0:5.0f}s]")
    main_df = pd.concat(frames, ignore_index=True)
    main_df.round(5).to_csv(out / "05a_hasil_per_replikasi.csv.gz", index=False)
    summ = summarize(main_df, ["sel", "skenario", "mult", "grup"])
    r4(summ).to_csv(out / "05_hasil_skenario.csv", index=False)
    r4(paired_differences(main_df)).to_csv(out / "06_selisih_berpasangan.csv", index=False)
    r4(calibration_check(summ, params, cells)).to_csv(out / "09_cek_kalibrasi.csv", index=False)
    plot_scenarios(summ, out / "fig_skenario.png")

    if cfg.n_reps_sweep > 0 and len(cfg.sweep_multipliers) > 0:
        log(f"[sim] sensitivitas laju kedatangan: {cfg.sweep_multipliers} x {cfg.n_reps_sweep} replikasi")
        fr = []
        for ci, p in enumerate(params):
            smp = {ln: models[(p.key, ln)]["sampler"] for ln in LANE_TYPES}
            for mult in cfg.sweep_multipliers:
                fr.append(run_cell(ci, p, smp, cfg, mult, cfg.n_reps_sweep))
            log(f"      {p.key} selesai [{time.time()-t0:5.0f}s]")
        sw = pd.concat(fr, ignore_index=True)
        ssum = summarize(sw, ["sel", "skenario", "mult", "grup"])
        r4(ssum).to_csv(out / "07_sensitivitas_laju.csv", index=False)
        r4(paired_differences(sw)).to_csv(out / "07b_selisih_sensitivitas.csv", index=False)
        plot_sensitivity(ssum, out / "fig_sensitivitas.png")
    log(f"[sim] selesai dalam {time.time()-t0:.0f}s")


def stage_verify(cells, cfg, out: Path) -> pd.DataFrame:
    log("[verify] verifikasi mesin simulasi")
    t0 = time.time()
    v = verify_engine(cells, cfg)
    r4(v).to_csv(out / "08_verifikasi_mesin.csv", index=False)
    for _, r in v.iterrows():
        log(f"      {'LULUS' if r['lulus'] else 'GAGAL':5s} {r['uji']}  (harapan={r['harapan']:.4g}, teramati={r['teramati']:.4g})")
    log(f"[verify] selesai dalam {time.time()-t0:.0f}s")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Model SimPy gerbang tap-out Karcis vs RFID")
    ap.add_argument("--csv", default=Config.csv_path)
    ap.add_argument("--out", default=Config.out_dir)
    ap.add_argument("--stage", choices=["fit", "sim", "verify", "all"], default="all")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--sweep-reps", type=int, default=None)
    ap.add_argument("--boot", type=int, default=None, help="replikasi bootstrap uji KS")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--service-model", choices=["auto", "parametric", "empirical"], default=None)
    ap.add_argument("--config", default=None, help="JSON override: lanes, arrivals_per_hour, initial_queue, dll")
    a = ap.parse_args(argv)

    cfg = Config(csv_path=a.csv, out_dir=a.out)
    if a.config:
        cfg.apply_overrides(a.config)
    if a.reps is not None:
        cfg.n_reps = a.reps
    if a.sweep_reps is not None:
        cfg.n_reps_sweep = a.sweep_reps
    if a.boot is not None:
        cfg.gof_boot = a.boot
    if a.seed is not None:
        cfg.seed = a.seed
    if a.service_model:
        cfg.service_model = a.service_model

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cells = load_cells(cfg.csv_path, cfg.min_plausible_s)
    log(f"Data: {len(cells)} sel ({', '.join(c.key for c in cells)}); simpy {simpy.__version__}")

    models = None
    if a.stage in ("fit", "all"):
        models = stage_fit(cells, cfg, out)
    if a.stage in ("verify", "all"):
        v = stage_verify(cells, cfg, out)
        if not v["lulus"].all():
            log("PERINGATAN: ada uji verifikasi yang gagal, hentikan dan periksa mesin.")
            if a.stage == "all":
                return 1
    if a.stage in ("sim", "all"):
        if models is None:
            models = load_models(out / "input_models.json")
        stage_sim(cells, cfg, out, models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
