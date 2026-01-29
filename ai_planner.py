# ai_planner.py
import os
import re
import time
import json
from typing import Optional, Dict, Any

import pandas as pd


# ========================= JSON PARSER ROBUSTO =========================

def parse_json_robust(txt: str) -> dict:
    """
    Parsing robusto di JSON da testo LLM.
    - Rimuove ``` fences
    - Normalizza virgolette “smart”
    - Estrae il primo oggetto JSON (con gestione stringhe/escape)
    - Se tronco/non bilanciato: tenta riparazione aggiungendo chiusure mancanti
    - Rimuove trailing commas
    """
    if txt is None:
        raise ValueError("Testo vuoto")

    s = str(txt).strip()

    # 1) rimuovi code fences ```json ... ```
    if s.startswith("```"):
        lines = s.splitlines()
        if lines:
            lines = lines[1:]  # drop first fence line
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    # 2) normalizza virgolette tipografiche
    s = (s.replace("“", '"').replace("”", '"')
           .replace("’", "'").replace("‘", "'"))

    # 3) trova inizio JSON
    start = s.find("{")
    if start == -1:
        raise ValueError("Nessun oggetto JSON trovato (manca '{')")

    # 4) scansione per trovare la fine del primo oggetto JSON bilanciando graffe
    depth = 0
    end = None
    in_str = False
    esc = False

    for i in range(start, len(s)):
        ch = s[i]

        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        else:
            if ch == '"':
                in_str = True
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break

    def _remove_trailing_commas(x: str) -> str:
        return re.sub(r",\s*([}\]])", r"\1", x)

    def _balance_brackets(x: str) -> str:
        oc = x.count("{"); cc = x.count("}")
        osq = x.count("["); csq = x.count("]")
        if csq < osq:
            x = x + ("]" * (osq - csq))
        if cc < oc:
            x = x + ("}" * (oc - cc))
        return x

    # 5) se end non trovato: ripara (caso tronco)
    if end is None:
        candidate = s[start:].strip()
        candidate = _remove_trailing_commas(candidate)
        candidate = _balance_brackets(candidate)
        try:
            return json.loads(candidate)
        except Exception as e:
            raise ValueError("JSON non bilanciato o non valido") from e

    # 6) candidato completo
    candidate = s[start:end+1].strip()

    # 7) parse diretto
    try:
        return json.loads(candidate)
    except Exception:
        pass

    # 8) trailing comma e riprova
    candidate2 = _remove_trailing_commas(candidate)
    return json.loads(candidate2)


# ========================= LLM (Gemini) =========================

def _get_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY non impostata. "
            "Imposta la variabile ambiente GEMINI_API_KEY con la tua API key."
        )
    return key


def _strip_md_code_fences(s: str) -> str:
    if not s:
        return s
    t = s.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        lines = lines[1:] if len(lines) > 1 else []
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def _extract_genai_text(resp) -> str:
    txt = getattr(resp, "text", None)
    if isinstance(txt, str) and txt.strip():
        return txt.strip()

    try:
        chunks = []
        for cand in getattr(resp, "candidates", []) or []:
            content = getattr(cand, "content", None)
            if not content:
                continue
            for p in getattr(content, "parts", []) or []:
                t = getattr(p, "text", None)
                if isinstance(t, str) and t.strip():
                    chunks.append(t)
        if chunks:
            return "".join(chunks).strip()
    except Exception:
        pass

    return str(resp).strip()


def llm_call(
    prompt: str,
    system: str = "",
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_output_tokens: int = 1200,
    timeout_s: int = 30,
    retries: int = 2,
    json_only: bool = False,
) -> str:
    api_key = _get_gemini_api_key()
    model = model or os.environ.get("GEMINI_MODEL", "gemini-1.5-pro")

    try:
        from google import genai
        from google.genai import types
    except Exception as e:
        raise RuntimeError("Libreria Gemini non trovata. Installa con: pip install google-genai") from e

    client = genai.Client(api_key=api_key)

    user_text = prompt
    if json_only:
        user_text += (
            "\n\nVINCOLO: Rispondi SOLO con JSON valido, "
            "senza testo extra, senza markdown e senza blocchi ```."
        )

    config = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json" if json_only else "text/plain",
    )
    if system:
        config.system_instruction = system

    last_err = None
    for attempt in range(retries + 1):
        try:
            t0 = time.time()
            resp = client.models.generate_content(model=model, contents=[user_text], config=config)

            if (time.time() - t0) > timeout_s:
                raise TimeoutError(f"Timeout soft superato: {timeout_s}s")

            txt = _extract_genai_text(resp)
            txt = (txt or "").strip()

            if json_only:
                txt = _strip_md_code_fences(txt)

            return txt

        except Exception as e:
            last_err = e
            time.sleep(1.2 * (attempt + 1))

    raise RuntimeError(f"Errore Gemini dopo {retries+1} tentativi: {last_err}")


# ========================= DIGEST + REPORT =========================

def _safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def build_planner_digest(
    riep_dip: pd.DataFrame,
    riep_comm: pd.DataFrame,
    cap_vs_dom: Optional[pd.DataFrame] = None,
    max_items: int = 10
) -> Dict[str, Any]:
    digest: Dict[str, Any] = {}

    # --- commesse ---
    if riep_comm is not None and len(riep_comm) > 0:
        cols = set(riep_comm.columns)

        def col_pick(candidates):
            for c in candidates:
                if c in cols:
                    return c
            return None

        c_gap = col_pick(["gap_ore", "gap"])
        c_prev = col_pick(["ore_previste", "ore_domanda", "ore_predette", "ore_tot_pred"])
        c_ass = col_pick(["ore_assegnate", "ore_coperte", "ore_plan"])

        tmp = riep_comm.copy()
        if c_gap is None:
            tmp["gap_ore"] = 0.0
            c_gap = "gap_ore"

        tmp[c_gap] = tmp[c_gap].apply(_safe_float)
        top_gap = tmp.sort_values(c_gap, ascending=False).head(max_items)

        digest_comm = []
        for _, r in top_gap.iterrows():
            item = {
                "societa": str(r.get("societa", "")),
                "commessa": str(r.get("commessa", r.get("cod_commessa", ""))),
                "gap_ore": _safe_float(r.get(c_gap, 0.0))
            }
            if c_prev:
                item["ore_domanda"] = _safe_float(r.get(c_prev, 0.0))
            if c_ass:
                item["ore_coperte"] = _safe_float(r.get(c_ass, 0.0))

            # pulizia
            item = {k: v for k, v in item.items() if str(v) not in ["", "nan", "NaT", "None"]}
            if item.get("commessa"):
                item["commessa"] = str(item["commessa"]).replace(" 00:00:00", "")

            if item.get("societa") or item.get("commessa"):
                digest_comm.append(item)

        digest["top_gap_commesse"] = digest_comm
        digest["kpi_commesse"] = {
            "gap_ore_tot": float(tmp[c_gap].sum()),
            "n_righe": int(len(tmp)),
        }

    # --- dipendenti (anonimi) ---
    if riep_dip is not None and len(riep_dip) > 0:
        tmp = riep_dip.copy()
        cols = set(tmp.columns)

        c_ore = None
        for c in ["ore_mese", "ore_totali", "ore", "ore_assegnate"]:
            if c in cols:
                c_ore = c
                break
        if c_ore is None:
            num_cols = [c for c in tmp.columns if pd.api.types.is_numeric_dtype(tmp[c])]
            c_ore = num_cols[0] if num_cols else None

        if c_ore:
            tmp[c_ore] = tmp[c_ore].apply(_safe_float)
            top_work = tmp.sort_values(c_ore, ascending=False).head(max_items)
            digest["top_carico_dip"] = [
                {"societa": str(r.get("societa", "")), "dip": f"DIP_{i+1}", "ore_mese": _safe_float(r.get(c_ore, 0.0))}
                for i, (_, r) in enumerate(top_work.iterrows())
            ]

    # --- gap capacità vs domanda ---
    if cap_vs_dom is not None and len(cap_vs_dom) > 0:
        tmp = cap_vs_dom.copy()
        if "gap_ore" in tmp.columns:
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


def generate_ai_planner_report(
    digest: dict,
    base_dir: str,
    debug: bool = True
) -> pd.DataFrame:
    system = (
        "Sei un assistente per il planner HR. "
        "Analizza i dati aggregati forniti e scrivi un report operativo. "
        "Non inventare numeri o entità non presenti nel digest. "
        "Rispondi in italiano. Stile business, concreto."
    )

    prompt = f"""
Digest (dati aggregati): {digest}

REGOLE OBBLIGATORIE:
- summary: SEMPRE presente
- risks: ALMENO 2 elementi
- actions: ALMENO 2 elementi
- questions: ALMENO 2 elementi
- Non lasciare MAI liste vuote
- Non inventare numeri non presenti nei dati
- NON usare markdown o blocchi ```json. Restituisci JSON puro.

Formato:
{{"summary": "...", "risks":[{{"title":"..","reason":"..","impact":".."}},...],
"actions":[{{"priority":"ALTA|MEDIA|BASSA","title":"..","expected_effect":".."}},...],
"questions":["..",".."]}}
"""

    txt = ""

    def _ensure_min_two(j: dict) -> dict:
        default_risks = [
            {"title": "Rischio copertura parziale",
             "reason": "Possibili gap tra domanda prevista e capacità disponibile",
             "impact": "Ritardi operativi o necessità di ripianificazione"},
            {"title": "Rischio carico squilibrato",
             "reason": "Carichi concentrati su pochi dipendenti o giorni",
             "impact": "Straordinari o calo qualità del servizio"},
        ]
        default_actions = [
            {"priority": "ALTA",
             "title": "Prioritizzare commesse con gap più alto",
             "expected_effect": "Riduzione scoperture e interventi urgenti"},
            {"priority": "MEDIA",
             "title": "Ribilanciare carichi su dipendenti/giorni",
             "expected_effect": "Riduzione straordinari e maggiore stabilità"},
        ]
        default_questions = [
            "Sono previste variazioni di organico (assunzioni/cessazioni) nel mese?",
            "Ci sono commesse con vincoli/frequenze non presenti nello storico?",
        ]

        if not isinstance(j, dict):
            j = {}

        if not j.get("summary"):
            j["summary"] = "Report non disponibile: summary non fornita dal modello."

        risks = j.get("risks")
        if not isinstance(risks, list):
            risks = []
        if len(risks) < 2:
            risks = (risks + default_risks)[:2]
        j["risks"] = risks

        actions = j.get("actions")
        if not isinstance(actions, list):
            actions = []
        if len(actions) < 2:
            actions = (actions + default_actions)[:2]
        j["actions"] = actions

        questions = j.get("questions")
        if not isinstance(questions, list):
            questions = []
        if len(questions) < 2:
            questions = (questions + default_questions)[:2]
        j["questions"] = questions

        return j

    def _to_rows(j: dict) -> pd.DataFrame:
        rows = [{"sezione": "SUMMARY", "testo": str(j.get("summary", "")).strip()}]

        for r in (j.get("risks", []) or [])[:5]:
            if isinstance(r, dict):
                rows.append({"sezione": "RISK",
                             "testo": f"{r.get('title','')} | {r.get('reason','')} | impatto: {r.get('impact','')}"})
            else:
                rows.append({"sezione": "RISK", "testo": str(r)})

        for a in (j.get("actions", []) or [])[:5]:
            if isinstance(a, dict):
                rows.append({"sezione": "ACTION",
                             "testo": f"[{a.get('priority','')}] {a.get('title','')} | effetto: {a.get('expected_effect','')}"})
            else:
                rows.append({"sezione": "ACTION", "testo": str(a)})

        for q in (j.get("questions", []) or [])[:5]:
            rows.append({"sezione": "QUESTION", "testo": str(q)})

        return pd.DataFrame(rows)

    try:
        txt = llm_call(
            prompt=prompt,
            system=system,
            json_only=True,
            temperature=0.2,
            max_output_tokens=2500,
            timeout_s=40,
            retries=1,
        )

        # raw debug
        try:
            with open(os.path.join(base_dir, "ai_planner_raw.txt"), "w", encoding="utf-8") as f:
                f.write(txt or "")
        except Exception:
            pass

        if debug:
            print("AI_PLANNER_REPORT raw (first 250 chars):", (txt or "")[:250].replace("\n", " "))
            print("AI_PLANNER_REPORT raw length:", len(txt or ""))

        j = parse_json_robust(txt)
        j = _ensure_min_two(j)
        return _to_rows(j)

    except Exception as e:
        try:
            if debug:
                print("AI_PLANNER_REPORT parse failed:", repr(e))

            repair_system = (
                "Sei un correttore. Devi restituire SOLO JSON valido, "
                "senza testo extra, senza markdown e senza blocchi ```."
            )
            repair_prompt = f"""
Trasforma in JSON valido ESATTO questo output.

OUTPUT:
{txt}

Regole:
- Chiavi obbligatorie: summary, risks, actions, questions
- risks/actions/questions devono avere ALMENO 2 elementi
- Rispondi SOLO JSON puro, senza markdown.
"""
            txt2 = llm_call(
                prompt=repair_prompt,
                system=repair_system,
                json_only=True,
                temperature=0.0,
                max_output_tokens=2500,
                timeout_s=40,
                retries=0,
            )

            try:
                with open(os.path.join(base_dir, "ai_planner_raw_repair.txt"), "w", encoding="utf-8") as f:
                    f.write(txt2 or "")
            except Exception:
                pass

            if debug:
                print("AI repair raw (first 250 chars):", (txt2 or "")[:250].replace("\n", " "))
                print("AI repair raw length:", len(txt2 or ""))

            j = parse_json_robust(txt2)
            j = _ensure_min_two(j)
            return _to_rows(j)

        except Exception as e2:
            return pd.DataFrame([
                {"sezione": "INFO", "testo": "AI_PLANNER_REPORT non generato (LLM non disponibile o errore chiamata)."},
                {"sezione": "ERROR", "testo": str(e)},
                {"sezione": "ERROR_REPAIR", "testo": str(e2)},
            ])
