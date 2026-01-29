#-------------------LIBRERIE-------------------
import re, warnings
import json
import time
import hashlib
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from pandas.tseries.offsets import MonthEnd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from ortools.sat.python import cp_model
from typing import Optional
from ai_planner import build_planner_digest, generate_ai_planner_report
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

warnings.filterwarnings("ignore", category=UserWarning) #nascondi warning

#-------------------INPUT/OUTPUT-------------------
INPUT_TOTALI = os.path.join(BASE_DIR, "totali_giornalieri_09_22-06_23.xlsx")
INPUT_SINGOLE = os.path.join(BASE_DIR, "singole_timbrature_09_22-06_23.xlsx")
INPUT_ANAG_ORARI = os.path.join(BASE_DIR, "anagrafiche_orari.xls")

OUT_PREVISIONI = os.path.join(BASE_DIR, "previsioni_mese_successivo.xlsx")
OUT_PLANNING   = os.path.join(BASE_DIR, "planning_mese_successivo.xlsx")

ASSENZE_LABELS = {"FERIE", "MALATTIA", "PERMESSO"} #parole che indicano che il dipendente non ha lavorato

#-------------------PARSING (pulizia, conversioni)-------------------
#Converte la data dei file Excel (7–8 cifre, per es. 1012023 o 01012023) in una data pandas. Se non riesce, mette NaT (mancante)
def parse_weird_date(x) -> pd.Timestamp:
    if pd.isna(x): return pd.NaT
    s = re.sub(r"\s+", "", str(x).strip())
    s = re.sub(r"\.0$", "", s)
    if not s.isdigit(): return pd.NaT
    if len(s) < 7 or len(s) > 8: return pd.NaT
    year = int(s[-4:])
    month = int(s[-6:-4])
    day = int(s[:-6])
    try:
        return pd.Timestamp(date(year, month, day))
    except Exception:
        return pd.NaT

#Converte un orario (formati diversi: Excel time, stringa HH:MM, timestamp) in minuti dalla mezzanotte. Se non capisce, mette NaN
def parse_time_to_minutes(t) -> float:
    if pd.isna(t): return np.nan
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        if 0 <= float(t) < 1.2:
            return float(t) * 24 * 60
    if isinstance(t, (pd.Timestamp, datetime)):
        return t.hour * 60 + t.minute + t.second/60
    if hasattr(t, "hour") and hasattr(t, "minute"):
        sec = getattr(t, "second", 0)
        return t.hour * 60 + t.minute + sec/60
    s = str(t).strip()
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$", s)
    if m:
        hh = int(m.group(1)); mm = int(m.group(2)); ss = int(m.group(3) or 0)
        return hh*60 + mm + ss/60
    return np.nan

#Normalizza il codice società come stringa, togliendo il .0
def norm_societa(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = re.sub(r"\.0$", "", s)  # 1362.0 -> 1362
    return s

#Normalizza il nome: toglie spazi doppi e mette tutto maiuscolo
def norm_name(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = re.sub(r"\s+", " ", s)
    return s.upper()

#Legge anagrafiche_orari.xls (A..J) e restituisce società, dipendente normalizzato, ore contrattuali per ogni giorno (lun...dom)
def load_anagrafiche_orari(path_xls: str) -> pd.DataFrame:
    try:
        #per .xls spesso serve xlrd
        df = pd.read_excel(path_xls)
    except ImportError as e:
        raise ImportError(
            "Per leggere file .xls serve il pacchetto 'xlrd'. "
            "Esegui: pip install xlrd oppure salva il file come .xlsx."
        ) from e

    #posizioni
    out = pd.DataFrame({
        "societa": df.iloc[:, 0].apply(norm_societa),
        "dipendente_norm": df.iloc[:, 1].apply(norm_name),
        "azienda_nome": df.iloc[:, 2].astype(str).str.strip(),
        "ore_lun": pd.to_numeric(df.iloc[:, 3], errors="coerce").fillna(0.0),
        "ore_mar": pd.to_numeric(df.iloc[:, 4], errors="coerce").fillna(0.0),
        "ore_mer": pd.to_numeric(df.iloc[:, 5], errors="coerce").fillna(0.0),
        "ore_gio": pd.to_numeric(df.iloc[:, 6], errors="coerce").fillna(0.0),
        "ore_ven": pd.to_numeric(df.iloc[:, 7], errors="coerce").fillna(0.0),
        "ore_sab": pd.to_numeric(df.iloc[:, 8], errors="coerce").fillna(0.0),
        "ore_dom": pd.to_numeric(df.iloc[:, 9], errors="coerce").fillna(0.0),
    })

    #eventuali valori negativi -> 0
    for c in ["ore_lun","ore_mar","ore_mer","ore_gio","ore_ven","ore_sab","ore_dom"]:
        out[c] = out[c].clip(lower=0.0)

    return out

#Dato l’ultimo giorno presente nei dati, crea la lista di giorni del mese successivo
def month_range_next(last_date: pd.Timestamp) -> pd.DatetimeIndex:
    first_next = (last_date + MonthEnd(0) + timedelta(days=1)).normalize()
    last_next = (first_next + MonthEnd(1)).normalize()
    return pd.date_range(first_next, last_next, freq="D")

#Evita che una commessa venga letta come data: se è un datetime lo trasforma in stringa YYYY-MM-DD (senza ora), altrimenti stringa pulita
def normalize_commessa(x) -> str:
    if pd.isna(x):
        return ""
    #Se pandas ha interpretato la commessa come data
    if isinstance(x, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(x).strftime("%Y-%m-%d")
    s = str(x).strip()
    #Se è una stringa che sembra una data con orario
    if re.match(r"^\d{4}-\d{2}-\d{2}\s+00:00:00$", s):
        return s.split()[0]
    return s

#-------------------FEATURE ENGINEERING (variabili per ML)-------------------
#Aggiunge colonne calendario dalla data: giorno settimana (dow), settimana (week, woy), mese (month), giorno (day)
def add_calendar_features(df: pd.DataFrame, date_col="data") -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df[date_col].dt.dayofweek
    iso = df[date_col].dt.isocalendar()
    df["week"] = iso.week.astype(int)
    df["woy"] = iso.week.astype(int)
    df["month"] = df[date_col].dt.month.astype(int)
    df["day"] = df[date_col].dt.day.astype(int)
    return df

#Aggiunge t_index: numero di giorni dall’inizio dello storico
def add_time_index(df: pd.DataFrame, date_col="data") -> pd.DataFrame:
    df = df.copy()
    base = df[date_col].min()
    df["t_index"] = (df[date_col] - base).dt.days.astype(int)
    return df

#Aggiunge medie mobili dello storico (7/14/28/56 giorni) per il target (es. ore totali). Servono a catturare trend e stagionalità
def add_rolling_features(df: pd.DataFrame, group_cols, target_col: str, windows=(7,14,28,56)) -> pd.DataFrame:
    df = df.sort_values(group_cols + ["data"]).copy()
    for w in windows:
        df[f"{target_col}_rollmean_{w}"] = (
            df.groupby(group_cols)[target_col]
              .transform(lambda s: s.rolling(w, min_periods=max(3, w//6)).mean())
        )
    return df

#Crea un OneHotEncoder compatibile con versioni diverse di sklearn
def _onehot_dense():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

#Costruisce pipeline: one-hot per categorie, lascia numeriche come sono, modello HistGradientBoostingRegressor. Serve per prevedere ore e accessi
def train_regressor(df: pd.DataFrame, target: str, cat_cols, num_cols):
    pre = ColumnTransformer(
        [("cat", _onehot_dense(), cat_cols),
         ("num", "passthrough", num_cols)],
        remainder="drop"
    )
    model = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.06, max_iter=450, random_state=42)
    pipe = Pipeline([("pre", pre), ("model", model)])
    pipe.fit(df[cat_cols + num_cols], df[target])
    return pipe

#Come sopra, ma con LogisticRegression bilanciata. Serve per prevedere la probabilità di assenza
def train_classifier(df: pd.DataFrame, target: str, cat_cols, num_cols):
    pre = ColumnTransformer(
        [("cat", _onehot_dense(), cat_cols),
         ("num", "passthrough", num_cols)],
        remainder="drop"
    )
    clf = LogisticRegression(max_iter=1500, class_weight="balanced")
    pipe = Pipeline([("pre", pre), ("model", clf)])
    pipe.fit(df[cat_cols + num_cols], df[target])
    return pipe

#Divide i dati in train/valid mantenendo l’ordine temporale (valid è la parte più recente)
def time_split(df: pd.DataFrame, date_col="data", valid_ratio=0.20):
    df = df.sort_values(date_col).copy()
    cut = df[date_col].quantile(1.0 - valid_ratio)
    train = df[df[date_col] <= cut]
    valid = df[df[date_col] > cut] if (df[date_col] > cut).any() else None
    return train, valid
def _safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default
#-------------------PLANNING HELPERS (preparazione vincoli e tasks)-------------------
#Calcola, per ogni (società, commessa), quanto spesso ciascun dipendente ci ha lavorato. Restituisce score (0-1): più alto = più naturale assegnarlo a quella commessa
def build_compatibility(master_hist: pd.DataFrame) -> pd.DataFrame:
    g = master_hist.groupby(["societa","commessa","dipendente"], as_index=False)["ore_lavorate"].sum()
    g["score"] = g["ore_lavorate"] / g.groupby(["societa","commessa"])["ore_lavorate"].transform("sum")
    g = g.drop(columns=["ore_lavorate"])
    return g

#Stima limiti realistici dallo storico: -max ore/giorno per dipendente = 95° percentile; -max ore/settimana = 90° percentile. Se mancano dati: fallback 8h/giorno e 40h/settimana (clippati)
def estimate_limits(master_hist: pd.DataFrame):
    d = master_hist.groupby(["societa","dipendente","data"], as_index=False)["ore_lavorate"].sum()
    w = master_hist.groupby(["societa","dipendente","week"], as_index=False)["ore_lavorate"].sum()

    max_day = d.groupby(["societa","dipendente"])["ore_lavorate"].quantile(0.95).reset_index(name="max_ore_giorno")
    max_week = w.groupby(["societa","dipendente"])["ore_lavorate"].quantile(0.90).reset_index(name="max_ore_settimana")

    lim = max_day.merge(max_week, on=["societa","dipendente"], how="outer")
    #fallback sensati
    lim["max_ore_giorno"] = lim["max_ore_giorno"].fillna(8.0).clip(4.0, 10.0)
    lim["max_ore_settimana"] = lim["max_ore_settimana"].fillna(40.0).clip(20.0, 60.0)
    return lim

#Trasforma la domanda prevista (ore per commessa/giorno) in blocchi di lavoro (task) da assegnare, es. blocchi da 4 ore
def make_tasks(demand_daily: pd.DataFrame, block_hours=4.0, min_block=1.0):
    tasks = []
    for _, r in demand_daily.iterrows():
        ore = float(r["ore_tot_pred"])
        if ore <= 0.01:
            continue
        remaining = ore
        while remaining > 0.01:
            b = min(block_hours, remaining)
            if b < min_block and remaining > min_block:
                b = min_block
            tasks.append({
                "societa": r["societa"],
                "commessa": r["commessa"],
                "data": r["data"],
                "week": int(r["week"]),
                "ore_blocco": float(round(b, 2))
            })
            remaining -= b
    return pd.DataFrame(tasks)

#-------------------SOLVER (ottimizzazione CP-SAT)-------------------
"""
1-Crea variabili: -x[t,e] = 1 se task t è assegnato al dipendente e; -gap[t] = 1 se task t non viene coperto
2-Vincolo: ogni task o va a 1 dipendente o diventa gap
3-Vincoli ore/giorno: -per ogni società + dipendente + giorno: somma ore assegnate ≤ capacità del giorno; -capacità = presa da anagrafiche_orari via cap_dow_key; -se manca in anagrafica: usa max_day stimato
4-Vincoli ore/settimana: somma ore ≤ max_week stimato
5-Funzione obiettivo (minimizza un costo): -gap costa tantissimo (W_GAP); -compatibilità “premia” (costo negativo); -assegnare a giorni con alta probabilità di assenza costa (W_ABS)
6-Risoluzione: OR-Tools trova la combinazione migliore
7-Output: tabella con righe assegnate + righe GAP
"""
def solve_planning(tasks: pd.DataFrame,
                   employees: pd.DataFrame,
                   compat: pd.DataFrame,
                   abs_pred: pd.DataFrame,
                   limits: pd.DataFrame,
                   cap_dow_key: dict):

    if tasks.empty:
        return pd.DataFrame(columns=["societa","data","commessa","dipendente","ore_assegnate","note"])

    #Indici
    tasks = tasks.reset_index(drop=True)
    emp = employees.reset_index(drop=True)

    #Chiavi per lookup veloci
    compat_key = {}
    for r in compat.itertuples(index=False):
        v = r.score
        compat_key[(r.societa, r.commessa, r.dipendente)] = 0.0 if (v is None or pd.isna(v)) else float(v)

    abs_key = {}
    for r in abs_pred.itertuples(index=False):
        v = r.p_assenza
        abs_key[(r.societa, r.dipendente, r.data)] = 0.0 if (v is None or pd.isna(v)) else float(v)
    lim_key = {(r.societa, r.dipendente): (float(r.max_ore_giorno), float(r.max_ore_settimana)) for r in limits.itertuples(index=False)}

    model = cp_model.CpModel()

    #Variabili: x[t,e] in {0,1}
    x = {}
    for t in range(len(tasks)):
        for e in range(len(emp)):
            x[(t, e)] = model.NewBoolVar(f"x_{t}_{e}")

    #Variabile gap per task (0/1): task non assegnato
    gap = {t: model.NewBoolVar(f"gap_{t}") for t in range(len(tasks))}

    #Ogni task: assegnato a 1 dipendente o gap
    for t in range(len(tasks)):
        model.Add(sum(x[(t,e)] for e in range(len(emp))) + gap[t] == 1)

    #Vincoli ore/giorno e ore/settimana
    #Pre-calcolo liste (societa, dipendente, data/week)
    task_rows = list(tasks.itertuples(index=False))
    emp_rows = list(emp.itertuples(index=False))

    #per ogni (societa, dipendente, data): somma ore_blocco <= max_ore_giorno
    all_days = sorted({(tr.societa, d, tr.data) for tr in task_rows for d in emp["dipendente"].unique()})
    #più efficiente: costruisco per ogni (soc, dip, day) solo se serve
    for soc in tasks["societa"].unique():
        for d in emp["dipendente"].unique():
            max_day, max_week = lim_key.get((soc, d), (8.0, 40.0))
            #giorni presenti in tasks per quella società
            for day in sorted(tasks.loc[tasks["societa"]==soc, "data"].unique()):
                relevant_t = [i for i,tr in enumerate(task_rows) if tr.societa==soc and tr.data==day]
                if not relevant_t: 
                    continue
                expr = []
                for t in relevant_t:
                    ore = int(round(task_rows[t].ore_blocco * 100))  #centesimi d’ora per interi
                    for e,er in enumerate(emp_rows):
                        if er.dipendente == d:
                            expr.append(x[(t,e)] * ore)
                if expr:
                    dow = pd.Timestamp(day).dayofweek  #0=lun ... 6=dom
                    cap = cap_dow_key.get((soc, norm_name(d), int(dow)), None)

                    #fallback: se non esiste in anagrafiche_orari, usa max_day stimato
                    if cap is None or np.isnan(cap):
                        cap = max_day

                    model.Add(sum(expr) <= int(round(cap * 100)))

            #settimane
            for wk in sorted(tasks.loc[tasks["societa"]==soc, "week"].unique()):
                relevant_t = [i for i,tr in enumerate(task_rows) if tr.societa==soc and tr.week==wk]
                if not relevant_t:
                    continue
                expr = []
                for t in relevant_t:
                    ore = int(round(task_rows[t].ore_blocco * 100))
                    for e,er in enumerate(emp_rows):
                        if er.dipendente == d:
                            expr.append(x[(t,e)] * ore)
                if expr:
                    model.Add(sum(expr) <= int(round(max_week*100)))

    #Obiettivo: minimizza gap, massimizza compatibilità, evita assenze probabili
    #Pesi
    W_GAP = 1000     #gap molto costoso
    W_COMP = 50      #compatibilità conta
    W_ABS = 200      #penalizza assegnare a chi ha rischio assenza

    obj_terms = []
    for t,tr in enumerate(task_rows):
        obj_terms.append(W_GAP * gap[t])
        for e,er in enumerate(emp_rows):
            d = er.dipendente
            #recupero valori con fallback
            comp = compat_key.get((tr.societa, tr.commessa, d), 0.0)
            p_abs = abs_key.get((tr.societa, d, tr.data), 0.0)

            #protezione NaN
            if comp is None or pd.isna(comp):
                comp = 0.0
            if p_abs is None or pd.isna(p_abs):
                p_abs = 0.0
            #massimo beneficio = alta compatibilità, basso rischio assenza
            #trasformazione in "costo": -comp (beneficio) + p_abs (costo)
            cost = int(round((-W_COMP*comp + W_ABS*p_abs)))
            obj_terms.append(cost * x[(t,e)])

    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)

    rows = []
    for t,tr in enumerate(task_rows):
        assigned = False
        for e,er in enumerate(emp_rows):
            if solver.Value(x[(t,e)]) == 1:
                assigned = True
                rows.append({
                    "societa": tr.societa,
                    "data": tr.data,
                    "commessa": tr.commessa,
                    "dipendente": er.dipendente,
                    "ore_assegnate": float(tr.ore_blocco),
                    "note": ""
                })
        if not assigned:
            rows.append({
                "societa": tr.societa,
                "data": tr.data,
                "commessa": tr.commessa,
                "dipendente": "",
                "ore_assegnate": float(tr.ore_blocco),
                "note": "GAP (non coperto)"
            })
    return pd.DataFrame(rows)


    # CAPACITA VS DOMANDA
    if cap_vs_dom is not None and len(cap_vs_dom) > 0 and "gap_ore" in cap_vs_dom.columns:
        tmp = cap_vs_dom.copy()
        tmp["gap_ore"] = tmp["gap_ore"].apply(_safe_float)
        top_days = tmp.sort_values("gap_ore", ascending=False).head(max_items)
        digest["top_gap_giorni_soc"] = [
            {
                "societa": str(r.get("societa", "")),
                "data": str(r.get("data", ""))[:10],
                "gap_ore": _safe_float(r.get("gap_ore", 0.0)),
                "ore_domanda": _safe_float(r.get("ore_domanda", 0.0)),
                "ore_cap_attesa": _safe_float(r.get("ore_capacita_attesa", 0.0)),
            }
            for _, r in top_days.iterrows()
        ]

    return digest
#-------------------MAIN-------------------
def main():
    # TEST GEMINI (opzionale)
    #try:
    #    test = llm_call(
    #        prompt='{"ok": true}',
    #        system="Rispondi solo JSON valido.",
    #        json_only=True,
    #        model=os.environ.get("GEMINI_MODEL", "gemini-1.5-pro"),
    #    )
    #    print("Gemini OK:", test)
    #except Exception as e:
    #    print("Gemini NON disponibile:", e)
    totali_raw = pd.read_excel(INPUT_TOTALI, header=0)
    singole_raw = pd.read_excel(INPUT_SINGOLE, header=0)

    #totali_giornalieri: A società, D nome, E cognome, F data, H commessa, K assenza
    totali = pd.DataFrame({
        "societa": totali_raw.iloc[:,0].astype(str).str.strip(),
        "nome": totali_raw.iloc[:,3].astype(str).str.strip(),
        "cognome": totali_raw.iloc[:,4].astype(str).str.strip(),
        "data": totali_raw.iloc[:,5].apply(parse_weird_date),
        "commessa": totali_raw.iloc[:,7].apply(normalize_commessa),
        "assenza_raw": totali_raw.iloc[:,10].astype(str).str.upper().str.strip()
    })
    totali["is_assenza"] = totali["assenza_raw"].isin(ASSENZE_LABELS).astype(int)
    totali["dipendente"] = (totali["nome"] + " " + totali["cognome"]).str.replace(r"\s+", " ", regex=True).str.strip()
    totali = totali.dropna(subset=["data"])

    #singole_timbrature: B nome, C cognome, I data, J inizio, L fine, M commessa, Q società
    singole = pd.DataFrame({
        "nome": singole_raw.iloc[:,1].astype(str).str.strip(),
        "cognome": singole_raw.iloc[:,2].astype(str).str.strip(),
        "data": singole_raw.iloc[:,8].apply(parse_weird_date),
        "inizio": singole_raw.iloc[:,9],
        "fine": singole_raw.iloc[:,11],
        "commessa": singole_raw.iloc[:,12].apply(normalize_commessa),
        "societa": singole_raw.iloc[:,16].astype(str).str.strip(),
    })
    singole["dipendente"] = (singole["nome"] + " " + singole["cognome"]).str.replace(r"\s+", " ", regex=True).str.strip()
    singole["min_inizio"] = singole["inizio"].apply(parse_time_to_minutes)
    singole["min_fine"] = singole["fine"].apply(parse_time_to_minutes)
    singole["durata_min"] = singole["min_fine"] - singole["min_inizio"]
    singole.loc[singole["durata_min"] < 0, "durata_min"] += 1440
    singole["ore_lavorate"] = singole["durata_min"] / 60.0
    singole["accessi"] = 1
    singole = singole.dropna(subset=["data"])

    last_date = pd.concat([totali["data"], singole["data"]]).max()
    horizon = month_range_next(last_date)

    #Master storico ore + assenze
    master = pd.merge(
        singole,
        totali[["societa","commessa","dipendente","data","is_assenza","assenza_raw"]],
        on=["societa","commessa","dipendente","data"],
        how="left"
    )
    master["is_assenza"] = master["is_assenza"].fillna(0).astype(int)
    master = add_calendar_features(master)
    master = add_time_index(master)

    #-------------------ANAGRAFICHE ORARI (VINCOLI CONTRATTUALI)-------------------
    anag = load_anagrafiche_orari(INPUT_ANAG_ORARI)

    #Normalizzazione dipendenti del master per match robusto
    master["dipendente_norm"] = master["dipendente"].apply(norm_name)

    #Creazione tabella "cap per dow" (0=lun ... 6=dom)
    anag_long = anag.melt(
        id_vars=["societa","dipendente_norm","azienda_nome"],
        value_vars=["ore_lun","ore_mar","ore_mer","ore_gio","ore_ven","ore_sab","ore_dom"],
        var_name="giorno",
        value_name="ore_contratto_giorno"
    )

    dow_map = {
        "ore_lun": 0,
        "ore_mar": 1,
        "ore_mer": 2,
        "ore_gio": 3,
        "ore_ven": 4,
        "ore_sab": 5,
        "ore_dom": 6,
    }
    anag_long["dow"] = anag_long["giorno"].map(dow_map).astype(int)
    anag_long = anag_long.drop(columns=["giorno"])

    #Dizionario rapido: (societa, dipendente_norm, dow) -> ore
    cap_dow_key = {
        (r.societa, r.dipendente_norm, int(r.dow)): float(r.ore_contratto_giorno)
        for r in anag_long.itertuples(index=False)
    }

    #-------------------ORARI STORICI-------------------
    #min_inizio e min_fine sono in minuti da mezzanotte (derivano dalle colonne J e L del file singole)
    #master arriva da singole
    master["ora_ingresso_dec"] = master["min_inizio"] / 60.0
    master["ora_uscita_dec"] = master["min_fine"] / 60.0

    #pattern per dipendente × commessa (più preciso)
    orari_dc = (
        master.dropna(subset=["ora_ingresso_dec", "ora_uscita_dec"])
        .groupby(["societa", "dipendente", "commessa"], as_index=False)
        .agg(
            ora_ingresso_media=("ora_ingresso_dec", "mean"),
            ora_uscita_media=("ora_uscita_dec", "mean")
        )
    )
    #fallback per sola commessa
    orari_c = (
        master.dropna(subset=["ora_ingresso_dec", "ora_uscita_dec"])
        .groupby(["societa", "commessa"], as_index=False)
        .agg(
            ora_ingresso_media=("ora_ingresso_dec", "mean"),
            ora_uscita_media=("ora_uscita_dec", "mean")
        )
    )
    #fallback per solo dipendente
    orari_d = (
        master.dropna(subset=["ora_ingresso_dec", "ora_uscita_dec"])
        .groupby(["societa", "dipendente"], as_index=False)
        .agg(
            ora_ingresso_media=("ora_ingresso_dec", "mean"),
            ora_uscita_media=("ora_uscita_dec", "mean")
        )
    )

    #-------------------PREVISIONI-------------------
    #1-Domanda per commessa
    comm_daily = master.groupby(["societa","commessa","data"], as_index=False).agg(
        ore_tot=("ore_lavorate","sum"),
        accessi_tot=("accessi","sum")
    )
    comm_daily = add_calendar_features(comm_daily)
    comm_daily = add_time_index(comm_daily)
    comm_daily = add_rolling_features(comm_daily, ["societa","commessa"], "ore_tot")
    comm_daily = add_rolling_features(comm_daily, ["societa","commessa"], "accessi_tot")
    for c in comm_daily.columns:
        if "rollmean" in c:
            comm_daily[c] = comm_daily[c].fillna(comm_daily[c].mean())

    cat_cd = ["societa","commessa","dow","month","woy"]
    num_cd = [c for c in comm_daily.columns if "rollmean" in c] + ["day","week","t_index"]

    train_cd, valid_cd = time_split(comm_daily, valid_ratio=0.20)
    reg_ore = train_regressor(train_cd, "ore_tot", cat_cd, num_cd)
    reg_acc = train_regressor(train_cd, "accessi_tot", cat_cd, num_cd)

    metrics = {}
    if valid_cd is not None and len(valid_cd) > 10:
        metrics["MAE_ore_tot"] = float(mean_absolute_error(valid_cd["ore_tot"], reg_ore.predict(valid_cd[cat_cd + num_cd])))
        metrics["MAE_accessi_tot"] = float(mean_absolute_error(valid_cd["accessi_tot"], reg_acc.predict(valid_cd[cat_cd + num_cd])))

    combos_cd = comm_daily[["societa","commessa"]].drop_duplicates()
    future_cd = combos_cd.assign(key=1).merge(pd.DataFrame({"data": horizon, "key":1}), on="key").drop(columns="key")
    future_cd = add_calendar_features(future_cd)
    base_date = comm_daily["data"].min()
    future_cd["t_index"] = (future_cd["data"] - base_date).dt.days.astype(int)

    last_feats_cd = (comm_daily.sort_values("data")
                     .groupby(["societa","commessa"], as_index=False)
                     .tail(1)[["societa","commessa"] + [c for c in comm_daily.columns if "rollmean" in c]])
    future_cd = future_cd.merge(last_feats_cd, on=["societa","commessa"], how="left")
    for c in [c for c in future_cd.columns if "rollmean" in c]:
        future_cd[c] = future_cd[c].fillna(comm_daily[c].mean())

    future_cd["ore_tot_pred"] = np.clip(reg_ore.predict(future_cd[cat_cd + num_cd]), 0, None)
    future_cd["accessi_tot_pred"] = np.clip(reg_acc.predict(future_cd[cat_cd + num_cd]), 0, None)

    comm_weekly = future_cd.groupby(["societa","commessa","week"], as_index=False).agg(
        ore_sett_pred=("ore_tot_pred","sum"),
        accessi_sett_pred=("accessi_tot_pred","sum")
    )
    comm_month = future_cd.groupby(["societa","commessa"], as_index=False).agg(
        ore_mese_pred=("ore_tot_pred","sum"),
        accessi_mese_pred=("accessi_tot_pred","sum")
    ).sort_values(["societa","ore_mese_pred"], ascending=[True, False])

    #2-Assenze (probabilità)
    abs_daily = totali.groupby(["societa","dipendente","data"], as_index=False).agg(is_assenza=("is_assenza","max"))
    abs_daily = add_calendar_features(abs_daily)
    abs_daily = add_time_index(abs_daily)
    abs_daily = add_rolling_features(abs_daily, ["societa","dipendente"], "is_assenza")
    for c in abs_daily.columns:
        if "rollmean" in c:
            abs_daily[c] = abs_daily[c].fillna(abs_daily[c].mean())

    cat_ab = ["societa","dipendente","dow","month","woy"]
    num_ab = [c for c in abs_daily.columns if "rollmean" in c] + ["day","week","t_index"]
    train_ab, _ = time_split(abs_daily, valid_ratio=0.20)
    clf_abs = train_classifier(train_ab, "is_assenza", cat_ab, num_ab)

    combos_ab = abs_daily[["societa","dipendente"]].drop_duplicates()
    future_ab = combos_ab.assign(key=1).merge(pd.DataFrame({"data": horizon, "key":1}), on="key").drop(columns="key")
    future_ab = add_calendar_features(future_ab)
    base_date_ab = abs_daily["data"].min()
    future_ab["t_index"] = (future_ab["data"] - base_date_ab).dt.days.astype(int)

    last_feats_ab = (abs_daily.sort_values("data")
                     .groupby(["societa","dipendente"], as_index=False)
                     .tail(1)[["societa","dipendente"] + [c for c in abs_daily.columns if "rollmean" in c]])
    future_ab = future_ab.merge(last_feats_ab, on=["societa","dipendente"], how="left")
    for c in [c for c in future_ab.columns if "rollmean" in c]:
        future_ab[c] = future_ab[c].fillna(abs_daily[c].mean())

    future_ab["p_assenza"] = clf_abs.predict_proba(future_ab[cat_ab + num_ab])[:,1]
    future_ab["p_assenza"] = future_ab["p_assenza"].fillna(0.0)
    future_ab["assenza_prevista_flag"] = (future_ab["p_assenza"] >= 0.5).astype(int)

    abs_month = future_ab.groupby(["societa","dipendente"], as_index=False).agg(
        giorni_previsti_assenza=("assenza_prevista_flag","sum"),
        giorni_attesi_assenza=("p_assenza","sum")
    ).sort_values(["societa","giorni_attesi_assenza"], ascending=[True, False])

    #-------------------CAPACITA DIPENDENTI (GG)-------------------
    #Elenco dipendenti/società dallo storico
    dip_soc = master[["societa", "dipendente"]].drop_duplicates().copy()
    dip_soc["dipendente_norm"] = dip_soc["dipendente"].apply(norm_name)
    #Griglia dipendente × giorno nel mese futuro
    cap_horizon = dip_soc.assign(key=1).merge(
        pd.DataFrame({"data": horizon, "key": 1}),
        on="key"
    ).drop(columns="key")
    cap_horizon["dow"] = cap_horizon["data"].dt.dayofweek
    def get_cap(row):
        return cap_dow_key.get(
            (row["societa"], row["dipendente_norm"], int(row["dow"])),
            0.0
        )
    cap_horizon["ore_contratto_giorno"] = cap_horizon.apply(get_cap, axis=1)
    #Rischio assenza
    cap_horizon = cap_horizon.merge(
        future_ab[["societa", "dipendente", "data", "p_assenza"]],
        on=["societa", "dipendente", "data"],
        how="left"
    )
    cap_horizon["p_assenza"] = cap_horizon["p_assenza"].fillna(0.0)
    #Capacità attesa (prudenziale): capacità * (1 - probabilità assenza)
    cap_horizon["ore_attese_giorno"] = cap_horizon["ore_contratto_giorno"] * (1.0 - cap_horizon["p_assenza"])

    #3-Ore dipendente×commessa
    ec_daily = master.groupby(["societa","dipendente","commessa","data"], as_index=False).agg(
        ore=("ore_lavorate","sum")
    )
    ec_daily = add_calendar_features(ec_daily)

    #-------------------CAPACITA VS DOMANDA (GG)-------------------
    dom_soc_day = future_cd.groupby(["societa", "data"], as_index=False).agg(
        ore_domanda=("ore_tot_pred", "sum")
    )
    cap_soc_day = cap_horizon.groupby(["societa", "data"], as_index=False).agg(
        ore_capacita=("ore_contratto_giorno", "sum"),
        ore_capacita_attesa=("ore_attese_giorno", "sum")
    )
    cap_vs_dom = dom_soc_day.merge(cap_soc_day, on=["societa", "data"], how="left").fillna(0.0)
    #gap (ore che “mancano”)
    cap_vs_dom["gap_ore"] = (cap_vs_dom["ore_domanda"] - cap_vs_dom["ore_capacita_attesa"]).clip(lower=0.0)

    #-------------------SCRITTURA EXCEL PREVISIONI-------------------
    info = pd.DataFrame({
        "chiave": ["file_totali","file_singole","output_previsioni","ultimo_giorno_dati","orizzonte_da","orizzonte_a","metriche_commessa_validazione"],
        "valore": [INPUT_TOTALI, INPUT_SINGOLE, OUT_PREVISIONI, str(last_date.date()), str(horizon.min().date()), str(horizon.max().date()), str(metrics)]
    })

    with pd.ExcelWriter(OUT_PREVISIONI, engine="openpyxl") as writer:
        info.to_excel(writer, sheet_name="INFO", index=False)
        future_cd.to_excel(writer, sheet_name="DOMANDA_COMMESSA_GG", index=False)
        comm_weekly.to_excel(writer, sheet_name="DOMANDA_COMMESSA_SETT", index=False)
        comm_month.to_excel(writer, sheet_name="DOMANDA_COMMESSA_MESE", index=False)
        future_ab.to_excel(writer, sheet_name="ASSENZE_DIP_GG", index=False)
        abs_month.to_excel(writer, sheet_name="ASSENZE_DIP_MESE", index=False)
        cap_horizon.to_excel(writer, sheet_name="CAPACITA_DIP_GG", index=False)
        cap_vs_dom.to_excel(writer, sheet_name="CAPACITA_VS_DOMANDA_GG", index=False)

    print("OK - creato:", OUT_PREVISIONI)

    #-------------------PLANNING-------------------
    #1-Tasks dal demand
    demand_for_tasks = future_cd[["societa","commessa","data","week","ore_tot_pred"]].copy()
    tasks = make_tasks(demand_for_tasks, block_hours=4.0, min_block=1.0)

    #2-Dipendenti per società (storici)
    employees = master[["societa","dipendente"]].drop_duplicates()

    #3-Compatibilità storica
    compat = build_compatibility(master)

    #4-Limiti ore/giorno e settimana stimati
    limits = estimate_limits(master)

    #5-Si risolve per ogni società separatamente (più stabile)
    plans = []
    for soc in tasks["societa"].unique():
        t_soc = tasks[tasks["societa"] == soc].copy()
        e_soc = employees[employees["societa"] == soc].copy()
        c_soc = compat[compat["societa"] == soc].copy()
        a_soc = future_ab[future_ab["societa"] == soc].copy()
        l_soc = limits[limits["societa"] == soc].copy()
        plan_soc = solve_planning(t_soc, e_soc, c_soc, a_soc, l_soc, cap_dow_key)
        plans.append(plan_soc)

    planning = pd.concat(plans, ignore_index=True) if plans else pd.DataFrame(
        columns=["societa","data","commessa","dipendente","ore_assegnate","note"]
    )

    #-------------------ASSEGNA ORARI AL PLANNING (NO OVERLAP)-------------------
    # >>> PUNTO 1: calcola week PRIMA della groupby.apply <<<
    planning["week"] = planning["data"].dt.isocalendar().week.astype(int)
    #1-Merge per ottenere orari preferiti (dipendente×commessa -> commessa -> dipendente)
    planning = planning.merge(
        orari_dc[["societa","dipendente","commessa","ora_ingresso_media"]],
        on=["societa","dipendente","commessa"],
        how="left"
    )

    planning = planning.merge(
        orari_c[["societa","commessa","ora_ingresso_media"]].rename(
            columns={"ora_ingresso_media": "ora_ingresso_media_c"}
        ),
        on=["societa","commessa"],
        how="left"
    )

    planning = planning.merge(
        orari_d[["societa","dipendente","ora_ingresso_media"]].rename(
            columns={"ora_ingresso_media": "ora_ingresso_media_d"}
        ),
        on=["societa","dipendente"],
        how="left"
    )

    def pick_preferred_start(row):
        #ordine: dipendente×commessa -> commessa -> dipendente -> default
        for c in ["ora_ingresso_media", "ora_ingresso_media_c", "ora_ingresso_media_d"]:
            if c in row and pd.notna(row[c]):
                return float(row[c])
        return 8.0  # default 08:00

    planning["start_pref_dec"] = planning.apply(pick_preferred_start, axis=1)

    #2-Slotting: per ogni dipendente e giorno, assegna orari in sequenza senza overlap
    def slot_employee_day(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()

        # Con include_groups=False, le colonne di grouping (societa/dipendente/data)
        # potrebbero NON essere presenti dentro g.
        # Quindi non possiamo fare affidamento su g["dipendente"].
        # Usiamo invece "note" per identificare righe GAP.
        if "note" in g.columns:
            if (g["note"].astype(str).str.contains("GAP", na=False)).all():
                g["ora_ingresso_dec"] = np.nan
                g["ora_uscita_dec"] = np.nan
                return g

        # Ordina per preferenza di start e commessa (se presenti)
        sort_cols = [c for c in ["start_pref_dec", "commessa"] if c in g.columns]
        if sort_cols:
            g = g.sort_values(sort_cols, kind="stable")

        cur = None
        starts = []
        ends = []

        for _, r in g.iterrows():
            ore = r.get("ore_assegnate", np.nan)
            if pd.isna(ore) or float(ore) <= 0:
                starts.append(np.nan)
                ends.append(np.nan)
                continue

            pref = r.get("start_pref_dec", 8.0)
            try:
                pref = float(pref)
            except Exception:
                pref = 8.0

            if cur is None:
                start = pref
            else:
                start = max(pref, cur)

            end = start + float(ore)

            starts.append(start)
            ends.append(end)
            cur = end

        g["ora_ingresso_dec"] = starts
        g["ora_uscita_dec"] = ends
        return g

    planning = (
         planning
        .groupby(["societa", "dipendente", "data"], dropna=False, group_keys=True)
        .apply(slot_employee_day, include_groups=False)
        .reset_index()   # <-- riporta societa/dipendente/data come colonne
        
    )
    planning = planning.drop(columns=[c for c in ["index", "level_3", "level_0"] if c in planning.columns])

    #3-Conversione decimali in time
    def dec_to_time(dec):
        if pd.isna(dec):
            return pd.NaT
        dec = float(dec)
        h = int(dec) % 24
        m = int(round((dec - int(dec)) * 60)) % 60
        return pd.to_datetime(f"{h:02d}:{m:02d}").time()

    planning["ora_ingresso"] = planning["ora_ingresso_dec"].apply(dec_to_time)
    planning["ora_uscita"] = planning["ora_uscita_dec"].apply(dec_to_time)

    #4-Flag se il turno finisce troppo tardi (es. oltre le 22:00)
    LATE_LIMIT = 22.0
    late_mask = planning["ora_uscita_dec"].notna() & (planning["ora_uscita_dec"] > LATE_LIMIT)
    planning.loc[late_mask, "note"] = planning.loc[late_mask, "note"].astype(str).str.strip()
    planning.loc[late_mask, "note"] = planning.loc[late_mask, "note"].where(planning.loc[late_mask, "note"] != "", "ATTENZIONE: fine oltre 22:00")
    planning.loc[late_mask & (planning["note"] != ""), "note"] = planning.loc[late_mask & (planning["note"] != ""), "note"] + " | ATTENZIONE: fine oltre 22:00"


    #Riepiloghi
    #planning["week"] = planning["data"].dt.isocalendar().week.astype(int)

    riepilogo_dip = planning.groupby(["societa","dipendente"], as_index=False).agg(
        ore_mese=("ore_assegnate","sum"),
        gap_blocchi=("note", lambda s: int((s == "GAP (non coperto)").sum()))
    )
    riepilogo_dip_week = planning.groupby(["societa","dipendente","week"], as_index=False).agg(
        ore_settimana=("ore_assegnate","sum")
    )

    riepilogo_commessa = planning.groupby(["societa","commessa"], as_index=False).agg(
        ore_assegnate=("ore_assegnate","sum"),
        gap_ore=("note", lambda s: 0.0)  # placeholder
    )
    #Gap ore per commessa = ore previste - assegnate
    pred_comm = comm_month.rename(columns={"ore_mese_pred":"ore_previste"})[["societa","commessa","ore_previste"]]
    riepilogo_commessa = riepilogo_commessa.merge(pred_comm, on=["societa","commessa"], how="left")
    riepilogo_commessa["ore_previste"] = riepilogo_commessa["ore_previste"].fillna(0.0)
    riepilogo_commessa["gap_ore"] = (riepilogo_commessa["ore_previste"] - riepilogo_commessa["ore_assegnate"]).clip(lower=0)

    #Export planning excel
    with pd.ExcelWriter(OUT_PLANNING, engine="openpyxl") as writer:
        planning.sort_values(["societa","data","commessa","dipendente"]).to_excel(writer, sheet_name="PLANNING", index=False)
        riepilogo_dip.sort_values(["societa","ore_mese"], ascending=[True, False]).to_excel(writer, sheet_name="RIEPILOGO_DIP", index=False)
        riepilogo_dip_week.sort_values(["societa","dipendente","week"]).to_excel(writer, sheet_name="RIEPILOGO_DIP_SETT", index=False)
        riepilogo_commessa.sort_values(["societa","gap_ore"], ascending=[True, False]).to_excel(writer, sheet_name="RIEPILOGO_COMMESSA", index=False)
        
        # ===== AI_PLANNER_REPORT (Gemini) =====
        try:
            digest = build_planner_digest(
                riep_dip=riepilogo_dip,
                riep_comm=riepilogo_commessa,
                cap_vs_dom=cap_vs_dom
            )
            ai_report = generate_ai_planner_report(digest, base_dir=BASE_DIR, debug=True)
        except Exception as e:
            ai_report = pd.DataFrame([{"sezione": "ERROR", "testo": str(e)}])

        ai_report.to_excel(writer, sheet_name="AI_PLANNER_REPORT", index=False)
    
    print("Working directory:", os.getcwd())
    print("OK - creato:", OUT_PLANNING)

if __name__ == "__main__":
    main()