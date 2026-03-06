import streamlit as st
import pandas as pd
import numpy as np
import joblib,json,os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(
    page_title = "🌳 India Tree Mortality Risk",
    page_icon  = "🌳",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp { background-color: #f2f6f2; }
.hdr {
    background: linear-gradient(135deg, #1b5e20, #43a047);
    padding: 22px 28px; border-radius: 14px;
    color: white; margin-bottom: 18px;
}
.hdr h1 { color: white; margin: 0; font-size: 2rem; }
.hdr p  { color: #c8e6c9; margin: 5px 0 0 0; }
.risk-HIGH   { background:#ffebee; border-left:7px solid #b71c1c;
               padding:18px; border-radius:10px; margin:12px 0; }
.risk-MEDIUM { background:#fff8e1; border-left:7px solid #e65100;
               padding:18px; border-radius:10px; margin:12px 0; }
.risk-LOW    { background:#e8f5e9; border-left:7px solid #1b5e20;
               padding:18px; border-radius:10px; margin:12px 0; }
.chip-g { display:inline-block; background:#e8f5e9; color:#1b5e20;
          padding:4px 12px; border-radius:20px; font-size:.85rem;
          margin:3px; font-weight:600; }
.chip-y { display:inline-block; background:#fff8e1; color:#e65100;
          padding:4px 12px; border-radius:20px; font-size:.85rem;
          margin:3px; font-weight:600; }
.chip-r { display:inline-block; background:#ffebee; color:#b71c1c;
          padding:4px 12px; border-radius:20px; font-size:.85rem;
          margin:3px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
DATA_DIR  = os.path.join(BASE, "data")

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    m   = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
    lsp = joblib.load(os.path.join(MODEL_DIR, "le_species.pkl"))
    lst = joblib.load(os.path.join(MODEL_DIR, "le_state.pkl"))
    with open(os.path.join(MODEL_DIR, "meta.json")) as f:
        meta = json.load(f)
    return m, lsp, lst, meta

# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    for name in ["india_cleaned.csv", "india_enriched.csv", "india_raw_trees.csv"]:
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            return pd.read_csv(p), name
    return pd.DataFrame(), "none"

model, le_sp, le_st, meta = load_model()
df, loaded = load_data()

FEATURES     = meta["features"]
SPECIES_LIST = sorted(meta["species_list"])
STATES_LIST  = sorted(meta["states_list"])
AUC          = meta["auc"]
F1           = meta["f1"]
N_RECORDS    = meta["n_records"]

# ── State coordinates ──────────────────────────────────────────────────────────
STATE_COORDS = {
    "Andhra Pradesh":   (15.91, 79.74),
    "Assam":            (26.20, 92.94),
    "Chhattisgarh":     (21.28, 81.87),
    "Gujarat":          (22.26, 71.19),
    "Himachal Pradesh": (31.10, 77.17),
    "Karnataka":        (15.32, 75.71),
    "Kerala":           (10.85, 76.27),
    "Madhya Pradesh":   (22.97, 78.66),
    "Maharashtra":      (19.75, 75.71),
    "Odisha":           (20.95, 85.10),
    "Rajasthan":        (27.02, 74.22),
    "Tamil Nadu":       (11.13, 78.66),
    "Telangana":        (17.12, 79.21),
    "Uttarakhand":      (30.07, 79.02),
    "West Bengal":      (22.99, 87.85),
    "Unknown":          (22.00, 78.00),
}

# ── Helper: climate from coordinates ──────────────────────────────────────────
def get_climate(lat, lon):
    rain    = float(np.clip(4000 - lat*80 - abs(lon-80)*20, 200, 4000))
    tmax    = float(np.clip(20 + lat*0.3 + abs(lon-78)*0.1, 18, 48))
    vpd     = float(np.clip((tmax-20)*0.08, 0.1, 5.0))
    ndvi    = float(np.clip(0.80 - (tmax-18)*0.01 + rain/8000, 0.15, 0.90))
    spi     = float(np.clip((rain-1200)/700, -3, 3))
    dry     = int(np.clip((1200-rain)/150, 0, 8))
    heat    = int(tmax > 40)
    drought = int(spi < -1.0)
    return rain, tmax, vpd, ndvi, spi, dry, heat, drought

# ── Helper: predict ────────────────────────────────────────────────────────────
def predict(lat, lon, elev, species, state):
    rain, tmax, vpd, ndvi, spi, dry, heat, drought = get_climate(lat, lon)
    sp_enc = int(le_sp.transform([species])[0]) if species in le_sp.classes_ else 0
    st_enc = int(le_st.transform([state])[0])   if state   in le_st.classes_ else 0
    row = {
        "latitude": lat,   "longitude": lon,   "elevation_m": elev,
        "annual_rain_mm": rain, "mean_tmax_c": tmax, "vpd_kpa": vpd,
        "ndvi_mean": ndvi, "spi_3month": spi,   "dry_months": dry,
        "heat_stress": heat, "drought_stress": drought,
        "species_enc": sp_enc, "state_enc": st_enc,
    }
    X    = pd.DataFrame([row])[FEATURES]
    prob = float(model.predict_proba(X)[0][1])
    if   prob >= 0.66: cat, emoji, col = "HIGH",   "🔴", "#b71c1c"
    elif prob >= 0.33: cat, emoji, col = "MEDIUM", "🟡", "#e65100"
    else:              cat, emoji, col = "LOW",    "🟢", "#1b5e20"
    return prob, cat, emoji, col, rain, tmax, vpd, ndvi, spi

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hdr">
  <h1>🌳 Tree Mortality Risk Prediction — India</h1>
  <p>GBIF Indian Tree Data · Random Forest Model · Predict from GPS Coordinates</p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("🤖 Model",       "Random Forest")
c2.metric("📊 ROC-AUC",     str(AUC))
c3.metric("🎯 F1-Score",    str(F1))
c4.metric("🌳 Records",     f"{N_RECORDS:,}")
c5.metric("🌿 Species",     str(len(SPECIES_LIST)))
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯  Predict Single Tree",
    "🗺️  India Risk Map",
    "📊  Data Analysis",
    "📋  Dataset Viewer",
])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — SINGLE TREE PREDICTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:
    st.subheader("🎯 Enter Tree Location & Details to Predict Mortality Risk")

    sel = st.selectbox(
        "📍 Quick-fill coordinates by Indian State",
        ["— Select a State —"] + sorted(STATE_COORDS.keys())
    )
    def_lat = STATE_COORDS[sel][0] if sel != "— Select a State —" else 20.59
    def_lon = STATE_COORDS[sel][1] if sel != "— Select a State —" else 78.96
    st.markdown("---")

    cL, cR = st.columns(2, gap="large")

    # ── Left column ────────────────────────────────────────────────────────────
    with cL:
        st.markdown("#### 📍 Location")
        lat  = st.number_input("Latitude  (°N)",  6.0,  37.0,
                               float(round(def_lat, 4)), 0.0001, format="%.4f",
                               help="India: 6° to 37° North")
        lon  = st.number_input("Longitude (°E)", 68.0,  98.0,
                               float(round(def_lon, 4)), 0.0001, format="%.4f",
                               help="India: 68° to 98° East")
        elev = st.slider("Elevation (metres)", 10, 3500, 300, 10)

        st.markdown("#### 🌿 Tree Details")
        sp  = st.selectbox("Tree Species", SPECIES_LIST)
        st_ = st.selectbox("State", STATES_LIST,
                           index=STATES_LIST.index(sel)
                           if sel in STATES_LIST else 0)

        st.markdown("#### 🗺️ Your Pin on India Map")
        fm, am = plt.subplots(figsize=(4.5, 3.8))
        am.set_facecolor("#dce8f5")
        am.fill([68,97,97,68],[6,6,37,37], color="#e8f5e9", alpha=0.45)
        am.plot([68,97,97,68,68],[6,6,37,37,6], "k-", lw=1, alpha=0.3)
        for sn,(slat,slon) in STATE_COORDS.items():
            if sn != "Unknown":
                am.plot(slon, slat, ".", color="#aaa", ms=4, alpha=0.5)
                am.text(slon+0.2, slat, sn, fontsize=4.5, color="#777", alpha=0.7)
        am.plot(lon, lat, marker="*", color="#c62828", ms=18, zorder=6)
        am.annotate(f" {lat:.2f}°N\n {lon:.2f}°E",
                    xy=(lon, lat), fontsize=8, color="#c62828", fontweight="bold")
        am.set_xlim(67, 98); am.set_ylim(5, 38)
        am.set_xlabel("Longitude °E", fontsize=8)
        am.set_ylabel("Latitude  °N", fontsize=8)
        am.set_title("📍 Selected Location", fontsize=9)
        am.grid(True, alpha=0.2)
        am.tick_params(labelsize=7)
        plt.tight_layout()
        st.pyplot(fm, use_container_width=True)
        plt.close()

    # ── Right column ───────────────────────────────────────────────────────────
    with cR:
        st.markdown("#### 🌦️ Climate (auto-calculated from coordinates)")
        r, t, v, n, s, d, h, dr = get_climate(lat, lon)

        ca, cb = st.columns(2)
        ca.metric("🌧️ Rainfall",   f"{r:.0f} mm/yr",
                  "Good" if r>1000 else "Low" if r>500 else "Critical")
        cb.metric("🌡️ Max Temp",   f"{t:.1f} °C",
                  "Safe" if t<35 else "Hot" if t<40 else "Extreme")
        ca.metric("💨 VPD",        f"{v:.2f} kPa")
        cb.metric("🌿 NDVI",       f"{n:.3f}",
                  "Healthy" if n>0.5 else "Moderate" if n>0.3 else "Stressed")
        ca.metric("📉 SPI Drought",f"{s:.2f}",
                  "Normal" if s>-1 else "Dry" if s>-2 else "Drought")
        cb.metric("☀️ Dry Months", f"{d} months")

        # NDVI health bar
        nc = "#1b5e20" if n>0.5 else ("#e65100" if n>0.3 else "#b71c1c")
        nl = "🌿 Healthy" if n>0.5 else ("⚠️ Moderate" if n>0.3 else "🍂 Stressed")
        st.markdown(f"""
        <div style="background:#f1f8e9;padding:12px;border-radius:10px;margin-top:8px">
            <b>Vegetation Health:</b>
            <span style="color:{nc};font-weight:bold"> {nl}</span>
            <div style="background:#ddd;border-radius:6px;height:14px;margin-top:6px">
                <div style="background:{nc};width:{int(n*100)}%;
                            height:14px;border-radius:6px"></div>
            </div>
            <small style="color:#777">{n:.0%} vegetation density</small>
        </div>""", unsafe_allow_html=True)

        # Condition chips
        st.markdown("**Condition Flags:**")
        chips = []
        chips.append(('✅ Good Rainfall'   if r>=900 else '⚠️ Low Rainfall'   if r>=500 else '🚨 Drought',
                      'g'                  if r>=900 else 'y'                  if r>=500 else 'r'))
        chips.append(('✅ Safe Temperature' if t<35  else '🌡️ High Temp'       if t<40  else '🔥 Extreme Heat',
                      'g'                  if t<35  else 'y'                  if t<40  else 'r'))
        chips.append(('✅ Good NDVI'        if n>=0.5 else '📉 Low NDVI'       if n>=0.3 else '📉 Critical NDVI',
                      'g'                  if n>=0.5 else 'y'                 if n>=0.3 else 'r'))
        chips.append(('✅ Good Elevation'   if 100<=elev<=2000 else '⛰️ High Elevation',
                      'g'                  if 100<=elev<=2000 else 'y'))
        chips.append(('✅ No Drought'       if s>-1 else '🌵 Mild Drought'     if s>-2  else '🏜️ Severe Drought',
                      'g'                  if s>-1 else 'y'                   if s>-2  else 'r'))
        html = " ".join(f'<span class="chip-{lv}">{lb}</span>' for lb,lv in chips)
        st.markdown(html, unsafe_allow_html=True)

    # ── Predict button ─────────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("🔍  PREDICT MORTALITY RISK", type="primary", use_container_width=True):
        prob, cat, emoji, col, rain, tmax, vpd, ndvi, spi = predict(
            lat, lon, elev, sp, st_)

        # Result banner
        st.markdown(f"""
        <div class="risk-{cat}">
            <h2 style="margin:0">{emoji} MORTALITY RISK : <b>{cat}</b></h2>
            <h3 style="margin:6px 0 2px 0">Risk Score : <b>{prob:.1%}</b></h3>
            <p style="margin:0;color:#444">
                🌿 <b>{sp}</b> &nbsp;·&nbsp;
                📍 {lat:.4f}°N, {lon:.4f}°E &nbsp;·&nbsp;
                ⛰️ {elev} m &nbsp;·&nbsp;
                🏛️ {st_}
            </p>
        </div>""", unsafe_allow_html=True)

        # Risk gauge chart
        fg, ag = plt.subplots(figsize=(10, 2.4))
        for i in range(100):
            ag.bar(i, 1,
                   color="#1b5e20" if i<33 else "#ef6c00" if i<66 else "#b71c1c",
                   width=1.0, edgecolor="none")
        ag.axvline(prob*100, color="white", lw=3.5, linestyle="--", zorder=5)
        ag.axvline(prob*100, color="black", lw=1.5, linestyle="--", zorder=6)
        ag.text(prob*100, 1.1, f"  {prob:.0%}", ha="left", fontsize=14,
                fontweight="bold", transform=ag.get_xaxis_transform())
        ag.set_xlim(0,100); ag.set_ylim(0,1); ag.set_yticks([])
        ag.set_xticks([0,33,66,100])
        ag.set_xticklabels(["0%\nSafe","33%\nLow","66%\nMedium","100%\nHigh"], fontsize=10)
        for spine in ag.spines.values(): spine.set_visible(False)
        ag.set_title("Risk Score Gauge", fontsize=11, pad=14)
        plt.tight_layout()
        st.pyplot(fg, use_container_width=True)
        plt.close()

        # Metric summary
        st.markdown("#### 📋 Summary")
        r1,r2,r3,r4,r5,r6 = st.columns(6)
        r1.metric("Risk Score",  f"{prob:.1%}")
        r2.metric("Rainfall",    f"{rain:.0f} mm")
        r3.metric("Max Temp",    f"{tmax:.1f} °C")
        r4.metric("NDVI",        f"{ndvi:.3f}")
        r5.metric("Elevation",   f"{elev} m")
        r6.metric("SPI",         f"{spi:.2f}")

        # Risk explanation
        st.markdown("#### 🔍 Why This Risk Score?")
        e1, e2 = st.columns(2)
        items = [
            (rain<500,  "r", "🚨 Critically low rainfall — severe drought"),
            (500<=rain<900, "y", "⚠️ Below-average rainfall"),
            (rain>=900, "g", "✅ Sufficient rainfall"),
            (tmax>42,   "r", "🔥 Extreme heat stress (>42°C)"),
            (38<tmax<=42,"y","🌡️ High temperature stress"),
            (tmax<=38,  "g", "✅ Temperature within safe range"),
            (ndvi<0.30, "r", "📉 Very low NDVI — vegetation severely stressed"),
            (0.30<=ndvi<0.50,"y","📉 Below-average vegetation health"),
            (ndvi>=0.50,"g", "✅ Healthy vegetation (NDVI OK)"),
            (elev>2000, "y", "⛰️ High elevation — harsh conditions"),
            (elev<80,   "y", "⛰️ Very low elevation — flooding risk"),
            (100<=elev<=2000,"g","✅ Elevation in suitable range"),
            (spi<-2,    "r", "🏜️ Severe drought (SPI < -2)"),
            (-2<=spi<-1,"y", "🌵 Mild drought conditions"),
            (spi>=-1,   "g", "✅ No drought stress"),
        ]
        shown = set()
        left_turn = True
        for cond, lv, label in items:
            if cond and label not in shown:
                shown.add(label)
                c = {"g":"chip-g","y":"chip-y","r":"chip-r"}[lv]
                html = f'<div style="margin:5px 0"><span class="{c}">{label}</span></div>'
                (e1 if left_turn else e2).markdown(html, unsafe_allow_html=True)
                left_turn = not left_turn

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — INDIA RISK MAP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.subheader("🗺️ India Tree Mortality Risk Map")
    st.caption("All trees from your downloaded GBIF data — coloured by predicted risk")

    f1, f2, f3 = st.columns(3)
    with f1:
        flt_st = st.selectbox("Filter by State",
            ["All States"] + sorted(df["state"].dropna().unique().tolist())
            if "state" in df.columns else ["All States"], key="map_st")
    with f2:
        flt_sp = st.selectbox("Filter by Species",
            ["All Species"] + sorted(df["species"].unique().tolist())
            if "species" in df.columns else ["All Species"], key="map_sp")
    with f3:
        n_show = st.slider("Trees to display", 50,
                           min(2000, max(50, len(df))),
                           min(500, len(df)), 50)

    mdf = df.copy()
    if flt_st != "All States"   and "state"   in mdf.columns: mdf = mdf[mdf["state"]   == flt_st]
    if flt_sp != "All Species"  and "species" in mdf.columns: mdf = mdf[mdf["species"] == flt_sp]
    mdf = mdf.dropna(subset=["latitude","longitude"])
    mdf = mdf.sample(min(n_show, len(mdf)), random_state=42).reset_index(drop=True)

    @st.cache_data
    def batch_predict(js):
        d = pd.read_json(js)
        d["annual_rain_mm"]  = (4000-d["latitude"]*80-(d["longitude"]-80).abs()*20).clip(200,4000)
        d["mean_tmax_c"]     = (20+d["latitude"]*0.3+(d["longitude"]-78).abs()*0.1).clip(18,48)
        d["vpd_kpa"]         = ((d["mean_tmax_c"]-20)*0.08).clip(0.1,5.0)
        d["ndvi_mean"]       = (0.80-(d["mean_tmax_c"]-18)*0.01+d["annual_rain_mm"]/8000).clip(0.15,0.90)
        d["spi_3month"]      = ((d["annual_rain_mm"]-1200)/700).clip(-3,3)
        d["dry_months"]      = ((1200-d["annual_rain_mm"])/150).clip(0,8)
        d["heat_stress"]     = (d["mean_tmax_c"]>40).astype(int)
        d["drought_stress"]  = (d["spi_3month"]<-1).astype(int)
        d["elevation_m"]     = d.get("elevation_m", pd.Series(500,index=d.index)).fillna(500)
        d["species_enc"]     = d["species"].apply(
            lambda x: int(le_sp.transform([x])[0]) if x in le_sp.classes_ else 0)
        d["state_enc"]       = d["state"].fillna("Unknown").apply(
            lambda x: int(le_st.transform([x])[0]) if x in le_st.classes_ else 0)
        return model.predict_proba(d[FEATURES].fillna(0))[:, 1]

    with st.spinner("🔄 Predicting risk scores..."):
        probs = batch_predict(mdf.to_json())
    mdf["risk_score"] = probs
    mdf["risk_cat"]   = pd.cut(probs, bins=[0,0.33,0.66,1.0],
                                labels=["Low","Medium","High"],
                                include_lowest=True).astype(str)

    # Draw India map
    fig_map, ax_map = plt.subplots(figsize=(14, 11))
    ax_map.set_facecolor("#cfe2f3")
    fig_map.patch.set_facecolor("#f2f6f2")
    ax_map.fill([68,97,97,68],[6,6,37,37], color="#e8f5e9", alpha=0.4)
    ax_map.plot([68,97,97,68,68],[6,6,37,37,6], "k-", lw=1.2, alpha=0.3)
    for sn,(slat,slon) in STATE_COORDS.items():
        if sn != "Unknown":
            ax_map.plot(slon, slat, "s", color="#bbb", ms=3.5, alpha=0.5)
            ax_map.text(slon+0.15, slat+0.1, sn, fontsize=5.5, color="#555", alpha=0.8)

    CM = {"Low":"#2e7d32", "Medium":"#ef6c00", "High":"#b71c1c"}
    SZ = {"Low":22, "Medium":42, "High":70}
    for cat, grp in mdf.groupby("risk_cat"):
        ax_map.scatter(grp["longitude"], grp["latitude"],
                       c=CM[cat], s=SZ[cat], alpha=0.80,
                       label=f"{cat} Risk  ({len(grp):,})",
                       edgecolors="white", linewidths=0.5, zorder=5)

    ax_map.set_xlim(67,98); ax_map.set_ylim(5,38)
    ax_map.set_xlabel("Longitude (°E)", fontsize=12)
    ax_map.set_ylabel("Latitude  (°N)", fontsize=12)
    title_s = flt_st if flt_st != "All States" else "All India"
    ax_map.set_title(f"🌳 Tree Mortality Risk Map — {title_s}  ({len(mdf):,} trees)",
                     fontsize=14, fontweight="bold")
    ax_map.legend(loc="lower left", fontsize=11, framealpha=0.92)
    ax_map.grid(True, alpha=0.15, linestyle="--")
    plt.tight_layout()
    st.pyplot(fig_map, use_container_width=True)
    plt.close()

    # Summary metrics
    s1,s2,s3,s4 = st.columns(4)
    s1.metric("Total Trees",    f"{len(mdf):,}")
    s2.metric("🔴 High Risk",   f"{(mdf['risk_cat']=='High').sum():,}",
              f"{(mdf['risk_cat']=='High').mean():.1%}")
    s3.metric("🟡 Medium Risk", f"{(mdf['risk_cat']=='Medium').sum():,}",
              f"{(mdf['risk_cat']=='Medium').mean():.1%}")
    s4.metric("🟢 Low Risk",    f"{(mdf['risk_cat']=='Low').sum():,}",
              f"{(mdf['risk_cat']=='Low').mean():.1%}")

    st.markdown("### 🔴 Top 10 Highest Risk Trees")
    top = mdf.nlargest(10,"risk_score")[
        ["species","state","latitude","longitude","elevation_m","risk_score","risk_cat"]
    ].reset_index(drop=True)
    top.index += 1
    st.dataframe(
        top.style.background_gradient(subset=["risk_score"], cmap="RdYlGn_r"),
        use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — DATA ANALYSIS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.subheader("📊 Dataset & Model Analysis")

    a1,a2,a3,a4 = st.columns(4)
    a1.metric("Total Records", f"{len(df):,}")
    a2.metric("Species",       df["species"].nunique() if "species" in df.columns else "—")
    a3.metric("States",        df["state"].nunique()   if "state"   in df.columns else "—")
    a4.metric("Model AUC",     str(AUC))

    fig_a, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig_a.suptitle("India GBIF Tree Data — Analysis", fontsize=14, fontweight="bold")

    # 1. Records by species
    sp_c = df["species"].value_counts().head(12)
    sp_l = [s.split("(")[1].replace(")","") if "(" in s else s for s in sp_c.index]
    axes[0,0].barh(sp_l, sp_c.values, color="#388e3c", edgecolor="white")
    axes[0,0].set_title("Records by Species"); axes[0,0].set_xlabel("Count")

    # 2. Records by state
    if "state" in df.columns:
        st_c = df["state"].value_counts().head(12)
        axes[0,1].barh(st_c.index, st_c.values, color="#1976d2", edgecolor="white")
    axes[0,1].set_title("Records by State"); axes[0,1].set_xlabel("Count")

    # 3. Elevation histogram
    if "elevation_m" in df.columns:
        axes[1,0].hist(df["elevation_m"].dropna(), bins=30,
                       color="#7b1fa2", edgecolor="white")
    axes[1,0].set_title("Elevation Distribution")
    axes[1,0].set_xlabel("Elevation (m)"); axes[1,0].set_ylabel("Count")

    # 4. Feature importance
    fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    axes[1,1].barh(fi.index, fi.values, color="#e64a19", edgecolor="white")
    axes[1,1].set_title("Feature Importance (What drives risk?)")
    axes[1,1].set_xlabel("Importance Score")

    plt.tight_layout()
    st.pyplot(fig_a, use_container_width=True)
    plt.close()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4 — DATASET VIEWER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.subheader("📋 Dataset Viewer")
    st.caption(f"Loaded file: **{loaded}** — {len(df):,} records")

    c1, c2 = st.columns(2)
    with c1:
        f_sp = st.multiselect(
            "Filter Species",
            df["species"].unique().tolist() if "species" in df.columns else [])
    with c2:
        f_st = st.multiselect(
            "Filter State",
            df["state"].dropna().unique().tolist() if "state" in df.columns else [])

    view = df.copy()
    if f_sp: view = view[view["species"].isin(f_sp)]
    if f_st: view = view[view["state"].isin(f_st)]

    st.dataframe(view.reset_index(drop=True), use_container_width=True, height=480)
    st.download_button(
        "⬇️  Download Filtered Data as CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="india_trees_filtered.csv",
        mime="text/csv")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#999;font-size:12px;padding:6px">
    🌳 India Tree Mortality Risk Prediction &nbsp;·&nbsp;
    Data: GBIF API &nbsp;·&nbsp;
    Model: Random Forest &nbsp;·&nbsp;
    Built with Streamlit
</div>
""", unsafe_allow_html=True)
