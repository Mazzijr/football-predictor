import streamlit as st
import requests
import pandas as pd
import numpy as np
from math import exp, factorial
from datetime import datetime
from pathlib import Path
import json

# ================= CONFIG =================
API_KEY = st.secrets["API_KEY"]
PASSWORD = st.secrets["APP_PASSWORD"]

COMPETITIONS = {
    "Serie A": "SA",
    "Premier League": "PL",
    "LaLiga": "PD",
    "Bundesliga": "BL1",
    "Ligue 1": "FL1",
}

HISTORY_FILE = Path("history_predictions.csv")
FACTORS_FILE = Path("team_factors.json")
SETTINGS_FILE = Path("settings.json")


# ================= SETTINGS =================
def load_settings() -> dict:
    if SETTINGS_FILE.exists():
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_settings(settings: dict):
    SETTINGS_FILE.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ================= LOGIN =================
st.set_page_config(page_title="European Football Predictor", layout="wide")
st.title("🔐 Accesso riservato")

pwd = st.text_input("Password", type="password")
if pwd != PASSWORD:
    st.stop()

st.success("Accesso consentito ✅")


# ================= API =================
@st.cache_data(ttl=3600)
def get_matches(comp_code: str, status: str) -> pd.DataFrame:
    url = f"https://api.football-data.org/v4/competitions/{comp_code}/matches"
    headers = {"X-Auth-Token": API_KEY}
    params = {"status": status}

    r = requests.get(url, headers=headers, params=params, timeout=20)
    if r.status_code != 200:
        return pd.DataFrame()

    data = r.json()
    rows = []
    for m in data.get("matches", []):
        ft = m["score"]["fullTime"]

        if status == "FINISHED":
            if ft["home"] is None or ft["away"] is None:
                continue

        rows.append(
            {
                "Data": m["utcDate"][:10],
                "Matchday": m.get("matchday"),
                "Casa": m["homeTeam"]["name"],
                "Trasferta": m["awayTeam"]["name"],
                "GolCasa": ft["home"],
                "GolTrasferta": ft["away"],
                "Status": m["status"],
            }
        )

    return pd.DataFrame(rows)


@st.cache_data(ttl=3600)
def get_finished_matches_range(comp_code: str, date_from: str, date_to: str) -> pd.DataFrame:
    """
    Scarica FINISHED nel range (per backtest).
    """
    url = f"https://api.football-data.org/v4/competitions/{comp_code}/matches"
    headers = {"X-Auth-Token": API_KEY}
    params = {"status": "FINISHED", "dateFrom": date_from, "dateTo": date_to}

    r = requests.get(url, headers=headers, params=params, timeout=25)
    if r.status_code != 200:
        return pd.DataFrame()

    data = r.json()
    rows = []
    for m in data.get("matches", []):
        ft = m["score"]["fullTime"]
        if ft["home"] is None or ft["away"] is None:
            continue

        rows.append(
            {
                "Data": m["utcDate"][:10],
                "Casa": m["homeTeam"]["name"],
                "Trasferta": m["awayTeam"]["name"],
                "GolCasa": int(ft["home"]),
                "GolTrasferta": int(ft["away"]),
            }
        )
    return pd.DataFrame(rows)


# ================= MODEL =================
def poisson_pmf(k: int, lam: float) -> float:
    return (lam**k) * exp(-lam) / factorial(k)


def last_n_team_matches(df_finished: pd.DataFrame, team: str, n: int) -> pd.DataFrame:
    tdf = df_finished[(df_finished["Casa"] == team) | (df_finished["Trasferta"] == team)].copy()
    if tdf.empty:
        return tdf
    tdf = tdf.sort_values("Data")
    return tdf.tail(n)


def points_in_match(row: pd.Series, team: str) -> int:
    hg, ag = int(row["GolCasa"]), int(row["GolTrasferta"])
    if row["Casa"] == team:
        return 3 if hg > ag else 1 if hg == ag else 0
    return 3 if ag > hg else 1 if ag == hg else 0


def form_multiplier(df_last: pd.DataFrame, team: str) -> float:
    """
    0.85..1.15 basato sui punti nelle ultime N.
    """
    if df_last.empty:
        return 1.0
    pts = sum(points_in_match(r, team) for _, r in df_last.iterrows())
    ratio = pts / (len(df_last) * 3)
    return 0.85 + ratio * 0.30


def ensure_team_factors():
    if "team_factors" not in st.session_state:
        st.session_state["team_factors"] = {}


def get_team_factors(team: str) -> dict:
    """
    att: influisce sul proprio xG
    def: influisce sullo xG dell'avversario
    coach: influisce sul proprio xG
    """
    ensure_team_factors()
    return st.session_state["team_factors"].get(team, {"att": 1.0, "def": 1.0, "coach": 1.0})


def estimate_xg(df_finished: pd.DataFrame, home: str, away: str, n_form: int) -> tuple[float, float]:
    avg_home = df_finished["GolCasa"].mean()
    avg_away = df_finished["GolTrasferta"].mean()

    home_games = df_finished[df_finished["Casa"] == home]
    away_games = df_finished[df_finished["Trasferta"] == away]

    home_scored = home_games["GolCasa"].mean() if len(home_games) else avg_home
    home_conceded = home_games["GolTrasferta"].mean() if len(home_games) else avg_away
    away_scored = away_games["GolTrasferta"].mean() if len(away_games) else avg_away
    away_conceded = away_games["GolCasa"].mean() if len(away_games) else avg_home

    home_att = home_scored / avg_home if avg_home else 1.0
    away_att = away_scored / avg_away if avg_away else 1.0
    home_def = home_conceded / avg_away if avg_away else 1.0
    away_def = away_conceded / avg_home if avg_home else 1.0

    home_form = form_multiplier(last_n_team_matches(df_finished, home, n_form), home)
    away_form = form_multiplier(last_n_team_matches(df_finished, away, n_form), away)

    home_adv = 1.05

    home_xg = avg_home * home_att * away_def * home_form * home_adv
    away_xg = avg_away * away_att * home_def * away_form

    hf = get_team_factors(home)
    af = get_team_factors(away)

    # attacco & coach
    home_xg *= hf["att"] * hf["coach"]
    away_xg *= af["att"] * af["coach"]

    # difesa: def < 1 => difesa peggiore => avversario xG aumenta (dividiamo)
    away_xg *= 1.0 / max(0.70, hf["def"])
    home_xg *= 1.0 / max(0.70, af["def"])

    home_xg = float(np.clip(home_xg, 0.2, 4.0))
    away_xg = float(np.clip(away_xg, 0.2, 4.0))
    return home_xg, away_xg


def predict_markets(home_xg: float, away_xg: float, max_goals: int = 6):
    mat = {}
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            mat[(i, j)] = poisson_pmf(i, home_xg) * poisson_pmf(j, away_xg)

    p1 = sum(p for (i, j), p in mat.items() if i > j)
    px = sum(p for (i, j), p in mat.items() if i == j)
    p2 = sum(p for (i, j), p in mat.items() if i < j)

    pover = sum(p for (i, j), p in mat.items() if i + j >= 3)
    punder = sum(p for (i, j), p in mat.items() if i + j <= 2)

    scores = {f"{i}-{j}": p for (i, j), p in mat.items()}
    top3 = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3])

    return p1, px, p2, pover, punder, top3


def pick_label(p1, px, p2, pover, punder):
    opts = {"1": p1, "X": px, "2": p2, "Over2.5": pover, "Under2.5": punder}
    k = max(opts, key=opts.get)
    return k, opts[k]


def is_best_match_by_pick(pick_prob: float, threshold: float) -> bool:
    return pick_prob >= threshold


# ================= STORAGE =================
def append_history(row: dict):
    df_row = pd.DataFrame([row])
    if HISTORY_FILE.exists():
        df_row.to_csv(HISTORY_FILE, mode="a", header=False, index=False, encoding="utf-8")
    else:
        df_row.to_csv(HISTORY_FILE, mode="w", header=True, index=False, encoding="utf-8")


def load_history() -> pd.DataFrame:
    if not HISTORY_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(HISTORY_FILE)


def save_factors_to_file():
    ensure_team_factors()
    FACTORS_FILE.write_text(json.dumps(st.session_state["team_factors"], ensure_ascii=False, indent=2), encoding="utf-8")


def load_factors_from_file():
    if FACTORS_FILE.exists():
        try:
            data = json.loads(FACTORS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                st.session_state["team_factors"] = data
        except Exception:
            pass


# init factors + settings
ensure_team_factors()
load_factors_from_file()
settings = load_settings()
default_thr = int(settings.get("best_thr_pct", 60))


# ================= BACKTEST CORE =================
def actual_outcome(row_match: pd.Series) -> dict:
    hg = int(row_match["GolCasa"])
    ag = int(row_match["GolTrasferta"])
    total = hg + ag

    res_1x2 = "1" if hg > ag else "X" if hg == ag else "2"
    ou = "Over2.5" if total >= 3 else "Under2.5"

    return {"1x2": res_1x2, "ou": ou}


def market_group(pick_market: str) -> str:
    if pick_market in ("1", "X", "2"):
        return "1X2"
    if pick_market in ("Over2.5", "Under2.5"):
        return "OU"
    return "ALTRO"


def run_backtest(hist: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if hist.empty:
        return pd.DataFrame(), pd.DataFrame()

    joined_rows = []
    not_found_rows = []

    for comp_code, sub in hist.groupby("comp_code"):
        date_min = str(pd.to_datetime(sub["date"]).min().date())
        date_max = str(pd.to_datetime(sub["date"]).max().date())

        df_real = get_finished_matches_range(comp_code, date_min, date_max)
        if df_real.empty:
            for _, r in sub.iterrows():
                not_found_rows.append(r.to_dict())
            continue

        df_real["_key"] = (
            df_real["Data"].astype(str)
            + "||"
            + df_real["Casa"].astype(str)
            + "||"
            + df_real["Trasferta"].astype(str)
        )
        real_map = df_real.set_index("_key")

        for _, r in sub.iterrows():
            key = f"{r['date']}||{r['home']}||{r['away']}"
            if key not in real_map.index:
                not_found_rows.append(r.to_dict())
                continue

            m = real_map.loc[key]
            act = actual_outcome(m)

            pick_mkt = r.get("pick_market")
            if pd.isna(pick_mkt) or pick_mkt is None:
                pick_mkt = str(r.get("pick", "")).split(" ")[0]

            grp = market_group(pick_mkt)
            hit = False
            if grp == "1X2":
                hit = pick_mkt == act["1x2"]
            elif grp == "OU":
                hit = pick_mkt == act["ou"]

            out = r.to_dict()
            out.update(
                {
                    "real_1x2": act["1x2"],
                    "real_ou": act["ou"],
                    "hit": bool(hit),
                    "market_group": grp,
                    "real_score": f"{int(m['GolCasa'])}-{int(m['GolTrasferta'])}",
                }
            )
            joined_rows.append(out)

    return pd.DataFrame(joined_rows), pd.DataFrame(not_found_rows)


# ================= UI MAIN =================
st.title("⚽ European Football Predictor")

campionato = st.sidebar.selectbox("Campionato", list(COMPETITIONS.keys()))
COMP = COMPETITIONS[campionato]

df_finished = get_matches(COMP, "FINISHED")
df_future = get_matches(COMP, "SCHEDULED")

if df_finished.empty:
    st.error("Nessun dato storico disponibile. Controlla API_KEY o limiti piano.")
    st.stop()

teams = sorted(set(df_finished["Casa"]) | set(df_finished["Trasferta"]))

# Sidebar layout
st.sidebar.markdown("---")
st.sidebar.header("Layout tabella")
table_width = st.sidebar.slider("Larghezza tabella (px)", 800, 2200, 1400, step=50)

# Sidebar modello
st.sidebar.markdown("---")
st.sidebar.header("Parametri modello")
n_form = st.sidebar.slider("Forma: ultime N partite", 3, 10, 5)
max_goals = st.sidebar.slider("Max gol simulati", 4, 8, 6)

# ⭐ soglia globale persistente
best_thr_pct = st.sidebar.slider("Soglia ⭐ (PickProb %)", 50, 80, default_thr, key="best_thr_pct")
best_threshold = best_thr_pct / 100
save_settings({"best_thr_pct": int(best_thr_pct)})  # autosave

# Sidebar fattori squadra
st.sidebar.markdown("---")
st.sidebar.header("Fattori per squadra (manuali)")
team_sel = st.sidebar.selectbox("Seleziona squadra", teams)
current = get_team_factors(team_sel)

att = st.sidebar.slider("ATT (70–110%)", 70, 110, int(current["att"] * 100)) / 100
defn = st.sidebar.slider("DIF (70–110%)", 70, 110, int(current["def"] * 100)) / 100
coach = st.sidebar.slider("Allenatore (80–110%)", 80, 110, int(current["coach"] * 100)) / 100

c1, c2 = st.sidebar.columns(2)
if c1.button("Salva fattori"):
    st.session_state["team_factors"][team_sel] = {"att": att, "def": defn, "coach": coach}
    save_factors_to_file()
    st.sidebar.success("Salvato ✅")
if c2.button("Reset fattori"):
    st.session_state["team_factors"] = {}
    save_factors_to_file()
    st.sidebar.info("Resettato")

with st.sidebar.expander("📌 Fattori salvati"):
    if st.session_state["team_factors"]:
        st.json(st.session_state["team_factors"])
        st.download_button(
            "Scarica team_factors.json",
            data=json.dumps(st.session_state["team_factors"], ensure_ascii=False, indent=2),
            file_name="team_factors.json",
            mime="application/json",
        )
    else:
        st.write("Nessun fattore salvato")

# Sidebar partita manuale
st.sidebar.markdown("---")
st.sidebar.header("Partita manuale")
m_home = st.sidebar.selectbox("Casa (manuale)", teams, key="manual_home")
m_away = st.sidebar.selectbox("Trasferta (manuale)", teams, key="manual_away")
if st.sidebar.button("Calcola manuale"):
    if m_home == m_away:
        st.sidebar.warning("Scegli due squadre diverse.")
    else:
        hx, ax = estimate_xg(df_finished, m_home, m_away, n_form=n_form)
        p1, px, p2, pover, punder, top3 = predict_markets(hx, ax, max_goals=max_goals)
        pick, pickp = pick_label(p1, px, p2, pover, punder)
        st.sidebar.markdown("### ✅ Risultato manuale")
        st.sidebar.write(f"xG: **{m_home} {hx:.2f} – {ax:.2f} {m_away}**")
        st.sidebar.write(f"Pick: **{pick}** ({pickp*100:.1f}%)")
        st.sidebar.write(f"1X2: **{p1*100:.1f}% / {px*100:.1f}% / {p2*100:.1f}%**")
        st.sidebar.write(f"Over/Under 2.5: **{pover*100:.1f}% / {punder*100:.1f}%**")
        st.sidebar.write(f"Score top: **{next(iter(top3.keys()))}**")

# ================= CALENDARIO =================
st.subheader(f"📅 Calendario + previsioni — {campionato}")

out_df = pd.DataFrame()
if df_future.empty:
    st.info("Nessuna partita in calendario (SCHEDULED) per questo campionato al momento.")
else:
    colf1, colf2, colf3, colf4 = st.columns(4)

    available_matchdays = sorted([x for x in df_future["Matchday"].dropna().unique()])
    if available_matchdays:
        md_choice = colf1.selectbox("Giornata (Matchday)", ["Tutte"] + [int(x) for x in available_matchdays])
    else:
        md_choice = "Tutte"
        colf1.caption("Matchday non disponibile")

    team_filter = colf2.selectbox("Filtro squadra", ["Tutte"] + teams)
    only_best = colf3.checkbox("Solo ⭐ migliori", value=False)
    search_text = colf4.text_input("Cerca (testo)", placeholder="es. Inter")

    df_future_view = df_future.copy()
    if md_choice != "Tutte":
        df_future_view = df_future_view[df_future_view["Matchday"] == md_choice]
    if team_filter != "Tutte":
        df_future_view = df_future_view[(df_future_view["Casa"] == team_filter) | (df_future_view["Trasferta"] == team_filter)]
    if search_text.strip():
        s = search_text.strip().lower()
        df_future_view = df_future_view[
            df_future_view["Casa"].str.lower().str.contains(s) |
            df_future_view["Trasferta"].str.lower().str.contains(s)
        ]

    rows = []
    for _, r in df_future_view.iterrows():
        home = r["Casa"]
        away = r["Trasferta"]

        home_xg, away_xg = estimate_xg(df_finished, home, away, n_form=n_form)
        p1, px, p2, pover, punder, top3 = predict_markets(home_xg, away_xg, max_goals=max_goals)

        pick, pickp = pick_label(p1, px, p2, pover, punder)
        best_flag = is_best_match_by_pick(pickp, best_threshold)
        best_score = next(iter(top3.keys()))

        rows.append({
            "⭐": "⭐" if best_flag else "",
            "Data": r["Data"],
            "Matchday": r.get("Matchday"),
            "Casa": home,
            "Trasferta": away,
            "PickMarket": pick,
            "PickProb": round(pickp * 100, 1),
            "Pick": f"{pick} ({pickp*100:.1f}%)",
            "1": round(p1 * 100, 1),
            "X": round(px * 100, 1),
            "2": round(p2 * 100, 1),
            "Over2.5": round(pover * 100, 1),
            "Under2.5": round(punder * 100, 1),
            "Score": best_score,
            "xG Casa": round(home_xg, 2),
            "xG Trasferta": round(away_xg, 2),
        })

    out_df = pd.DataFrame(rows)
    if only_best and not out_df.empty:
        out_df = out_df[out_df["⭐"] == "⭐"].copy()
    if not out_df.empty:
        out_df = out_df.sort_values(by="PickProb", ascending=False).reset_index(drop=True)

    def highlight_best(row):
        return ["font-weight: 700"] * len(row) if row["⭐"] == "⭐" else [""] * len(row)

    st.caption("⭐ = partita migliore se la probabilità del PICK consigliato supera la soglia.")
    st.dataframe(out_df.style.apply(highlight_best, axis=1), width=table_width)

    # Export rapido
    st.markdown("#### ⬇️ Export rapido")
    best_df = out_df[out_df["⭐"] == "⭐"].copy() if not out_df.empty else pd.DataFrame()
    cxa, cxb = st.columns(2)

    if not out_df.empty:
        cxa.download_button(
            "Scarica CSV partite filtrate",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{COMP}_filtered_predictions.csv",
            mime="text/csv",
        )
    else:
        cxa.caption("Nessun dato nel filtro attuale")

    if not best_df.empty:
        cxb.download_button(
            "Scarica CSV solo ⭐ migliori",
            data=best_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{COMP}_best_predictions.csv",
            mime="text/csv",
        )
    else:
        cxb.caption("Nessuna ⭐ in questo filtro")

# ================= STORICO =================
st.markdown("### 💾 Storico previsioni")
if st.button("Salva nello storico"):
    if out_df.empty:
        st.warning("Niente da salvare (tabella vuota).")
    else:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for _, rr in out_df.iterrows():
            append_history({
                "timestamp": now,
                "competition": campionato,
                "comp_code": COMP,
                "matchday": rr["Matchday"],
                "date": rr["Data"],
                "home": rr["Casa"],
                "away": rr["Trasferta"],
                "pick": rr["Pick"],
                "pick_market": rr["PickMarket"],
                "pick_prob": rr["PickProb"],
                "best_flag": rr["⭐"] == "⭐",
                "p1": rr["1"], "px": rr["X"], "p2": rr["2"],
                "over25": rr["Over2.5"], "under25": rr["Under2.5"],
                "score": rr["Score"],
                "xg_home": rr["xG Casa"], "xg_away": rr["xG Trasferta"],
                "form_n": n_form,
                "team_factors": json.dumps(st.session_state["team_factors"], ensure_ascii=False),
            })
        st.success("Storico aggiornato ✅ (history_predictions.csv)")

with st.expander("📜 Visualizza storico"):
    hist = load_history()
    if hist.empty:
        st.info("Nessuno storico ancora.")
    else:
        st.dataframe(hist.tail(300), width=table_width)
        st.download_button(
            "Download history_predictions.csv",
            data=hist.to_csv(index=False).encode("utf-8"),
            file_name="history_predictions.csv",
            mime="text/csv",
        )

# ================= BACKTEST + AUTO THRESHOLD =================
st.markdown("## 🧪 Backtest automatico + soglia ⭐ migliore (globale)")

hist = load_history()
if hist.empty:
    st.info("Per il backtest devi prima salvare qualche previsione nello storico.")
else:
    colb1, colb2, colb3 = st.columns(3)
    run_btn = colb1.button("Esegui backtest")
    min_n = colb2.number_input("Min match per valutare una soglia", min_value=10, max_value=5000, value=30, step=10)
    thr_max = colb3.slider("Soglia max da testare (%)", 60, 90, 80)

    if run_btn:
        joined, not_found = run_backtest(hist)

        if joined.empty:
            st.warning("Nessun match valutabile. Partite non FINISHED o mismatch nomi/data.")
        else:
            total = len(joined)
            acc = joined["hit"].mean() * 100

            st.subheader("📌 Risultati complessivi")
            c1, c2, c3 = st.columns(3)
            c1.metric("Previsioni valutate", f"{total}")
            c2.metric("Accuracy PICK", f"{acc:.1f}%")
            c3.metric("Non trovate", f"{len(not_found)}")

            st.subheader("📊 Accuracy per tipo mercato")
            by_grp = joined.groupby("market_group")["hit"].mean().reset_index()
            by_grp["accuracy_%"] = (by_grp["hit"] * 100).round(1)
            st.dataframe(by_grp[["market_group", "accuracy_%"]], width=table_width)

            st.subheader("🏁 Accuracy per campionato")
            by_comp = joined.groupby("comp_code")["hit"].mean().reset_index()
            by_comp["accuracy_%"] = (by_comp["hit"] * 100).round(1)
            st.dataframe(by_comp[["comp_code", "accuracy_%"]], width=table_width)

            st.subheader("⭐ Soglia globale migliore (PickProb)")
            thresholds = list(range(50, thr_max + 1, 2))
            rows_thr = []
            for t in thresholds:
                sub = joined[joined["pick_prob"] >= t].copy()
                n = len(sub)
                if n == 0:
                    rows_thr.append({"Soglia_%": t, "Match": 0, "Accuracy_%": np.nan})
                else:
                    rows_thr.append({"Soglia_%": t, "Match": n, "Accuracy_%": round(sub["hit"].mean() * 100, 2)})

            thr_df = pd.DataFrame(rows_thr)
            candidates = thr_df.dropna().copy()
            candidates = candidates[candidates["Match"] >= int(min_n)]

            if candidates.empty:
                st.warning(f"Nessuna soglia ha almeno {min_n} match. Abbassa 'Min match' o salva più storico.")
            else:
                best = candidates.sort_values(["Accuracy_%", "Match"], ascending=[False, False]).iloc[0]
                best_thr = int(best["Soglia_%"])
                best_acc = float(best["Accuracy_%"])
                best_n = int(best["Match"])

                cA, cB, cC = st.columns(3)
                cA.metric("Soglia consigliata ⭐", f"{best_thr}%")
                cB.metric("Accuracy a soglia", f"{best_acc:.2f}%")
                cC.metric("Match inclusi", f"{best_n}")

                if st.button("✅ Applica soglia consigliata (globale)"):
                    st.session_state["best_thr_pct"] = best_thr
                    save_settings({"best_thr_pct": int(best_thr)})
                    st.success(f"Soglia ⭐ impostata a {best_thr}% (salvata)")
                    st.rerun()

            st.dataframe(thr_df.sort_values("Soglia_%"), width=table_width)

            with st.expander("🔎 Dettaglio backtest (ultime 200 righe)"):
                cols = [
                    "timestamp", "comp_code", "date", "home", "away",
                    "pick_market", "pick_prob", "real_1x2", "real_ou",
                    "real_score", "hit", "market_group"
                ]
                st.dataframe(joined[[c for c in cols if c in joined.columns]].tail(200), width=table_width)

            if not not_found.empty:
                with st.expander("⚠️ Match non trovati (da controllare nomi/data)"):
                    cols_nf = ["timestamp", "comp_code", "date", "home", "away", "pick_market", "pick_prob"]
                    st.dataframe(not_found[[c for c in cols_nf if c in not_found.columns]].tail(200), width=table_width)
                    st.caption("Se vedi tanti 'non trovati', spesso è per differenze nei nomi squadra o data.")
