"""موقع التنبؤ بالغبار والعواصف الغبارية في المملكة العربية السعودية (Streamlit)."""
import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dustlib as dl

st.set_page_config(page_title="التنبؤ بالغبار في السعودية", page_icon="🌪️", layout="wide")

st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"] { font-family: "Segoe UI", Tahoma, "Noto Naskh Arabic", sans-serif; }
[data-testid="stMarkdownContainer"], [data-testid="stMetric"], [data-testid="stCaptionContainer"],
[data-testid="stAlert"], .stTabs [data-baseweb="tab-list"] { direction: rtl; text-align: right; }
[data-testid="stSidebar"] * { direction: rtl; text-align: right; }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"], [data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"] { direction: ltr; unicode-bidi: plaintext; }
.risk-box { border-radius: 14px; padding: 18px 22px; color: #fff; text-align: center; }
.risk-box .big { font-size: 2.6rem; font-weight: 700; line-height: 1.1; }
.risk-box .lvl { font-size: 1.25rem; opacity: .95; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_model():
    return dl.load_model()


@st.cache_data
def get_series():
    return dl.load_series()


@st.cache_data
def get_fds():
    return dl.load_fds()


@st.cache_data(ttl=3600, show_spinner=False)
def get_live(days: int):
    model = get_model()
    return dl.fetch_live(dl.city_info(model), model, days)


model, series, fds = get_model(), get_series(), get_fds()
info = dl.city_info(model)
CITIES = list(info)
THR = model["metrics"]["gradient_boosting"]["threshold"]
ar = dl.CITY_AR


def city_label(c):
    return ar.get(c, c)


def risk_box(p):
    name, color = dl.risk_level(p)
    st.markdown(f'<div class="risk-box" style="background:{color}"><div class="lvl">احتمال يوم غبار كثيف</div>'
                f'<div class="big">{p:.1%}</div><div class="lvl">مستوى الخطر: {name}</div></div>',
                unsafe_allow_html=True)


def saudi_map(df, value_col="prob", height=520):
    colors = [dl.risk_level(v)[1] for v in df[value_col]]
    fig = go.Figure(go.Scattermap(
        lat=[info[c]["lat"] for c in df["city"]], lon=[info[c]["lon"] for c in df["city"]],
        mode="markers+text", text=[f"{city_label(c)}<br>{v:.1%}" for c, v in zip(df["city"], df[value_col])],
        textposition="top center", textfont=dict(size=13),
        marker=dict(size=[18 + 70 * min(v, 0.6) for v in df[value_col]], color=colors, opacity=0.8),
        hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(map=dict(style="open-street-map", center=dict(lat=24.5, lon=44.5), zoom=4.4),
                      margin=dict(l=0, r=0, t=0, b=0), height=height)
    return fig


st.title("🌪️ التنبؤ بالغبار في المملكة العربية السعودية")
st.caption("نموذج تعلّم آلي مدرَّب على بيانات ناسا اليومية 2015–2024 لتسع مدن، ومقارَن بسجل MODIS الفضائي للعواصف الغبارية. "
           "ليس نشرة رسمية؛ لتحذيرات الغبار تابع المركز الوطني للأرصاد.")

tab_live, tab_sim, tab_explore, tab_perf, tab_about = st.tabs(
    ["📡 التوقع المباشر", "🎚️ محاكاة سيناريو", "📊 استكشاف البيانات", "🧪 أداء النموذج", "ℹ️ عن المشروع"])

# ===================================================================== التوقع المباشر
with tab_live:
    st.subheader("احتمال يوم غبار كثيف خلال الأيام القادمة")
    st.caption("يُحسب من توقعات Open-Meteo (الرياح والحرارة والرطوبة والضغط والأمطار وعكارة الجو CAMS) "
               "ويُمرَّر إلى النموذج. أُخذت رطوبة التربة من متوسط المدينة للشهر. النتيجة تقريبية لأن مصدر المدخلات "
               "يختلف عن بيانات التدريب (MERRA-2 / CERES).")
    days = st.radio("عدد الأيام", [3, 5], index=1, horizontal=True)
    try:
        with st.spinner("جارٍ جلب التوقعات..."):
            live = get_live(days)
    except Exception as e:  # noqa: BLE001
        live = None
        st.error(f"تعذّر جلب التوقعات المباشرة ({type(e).__name__}). جرّب تبويب «محاكاة سيناريو» أو أعد المحاولة لاحقاً.")

    if live is not None and len(live) and not live.attrs.get("aod_live", True):
        st.warning("تعذّر جلب عكارة الجو (CAMS)، فاستُخدم متوسط المدينة التاريخي بدلاً منها. "
                   "هذا يُضعف الدقة لأن عكارة الأمس أهم عامل في النموذج.")
    if live is not None and len(live):
        dates = sorted(live["date"].unique())
        labels = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]
        pick = st.select_slider("اليوم", options=labels, value=labels[0])
        day = live[live["date"] == pd.Timestamp(pick)].sort_values("prob", ascending=False)

        c1, c2 = st.columns([3, 2])
        with c1:
            st.plotly_chart(saudi_map(day), width="stretch")
        with c2:
            top = day.iloc[0]
            st.markdown(f"**أعلى خطر في هذا اليوم:** {city_label(top['city'])}")
            risk_box(float(top["prob"]))
            tbl = pd.DataFrame({
                "المدينة": [city_label(c) for c in day["city"]],
                "الاحتمال": [f"{p:.1%}" for p in day["prob"]],
                "المستوى": [dl.risk_level(p)[0] for p in day["prob"]],
                "أقصى رياح (م/ث)": day["ws_max"].round(1).values,
                "عكارة أمس (AOD)": day["aod_lag1"].round(2).values,
            })
            st.dataframe(tbl, hide_index=True, width="stretch")

        st.markdown("##### مسار الاحتمال حسب المدينة")
        sel = st.multiselect("المدن", CITIES, default=["Riyadh", "Dammam", "Jeddah"], format_func=city_label)
        fig = go.Figure()
        for c in sel:
            d = live[live["city"] == c]
            fig.add_scatter(x=d["date"], y=d["prob"], mode="lines+markers", name=city_label(c))
        fig.add_hline(y=THR, line_dash="dash", line_color="#c92a2a",
                      annotation_text=f"حد التنبيه {THR:.0%}", annotation_position="top left")
        fig.update_layout(yaxis=dict(tickformat=".0%", title="احتمال يوم غبار"), height=380,
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"حد التنبيه {THR:.0%} هو العتبة التي تعظّم مقياس F1 في التدريب. "
                   "الاحتمال الأساسي لأي يوم عشوائي نحو 1%.")

# ===================================================================== محاكاة سيناريو
with tab_sim:
    st.subheader("جرّب ظروفاً جوية وشاهد احتمال الغبار")
    a, b = st.columns(2)
    city = a.selectbox("المدينة", CITIES, format_func=city_label, key="sim_city")
    date = b.date_input("التاريخ (يحدد الموسم)", value=dt.date.today(), key="sim_date")
    c = model["climatology"][city][str(date.month)]
    k = f"{city}-{date.month}"  # يعيد ضبط المنزلقات عند تغيّر المدينة أو الشهر
    st.caption("القيم الابتدائية هي الوسيط التاريخي للمدينة في هذا الشهر.")

    s1, s2, s3 = st.columns(3)
    ws_max = s1.slider("أقصى سرعة رياح (م/ث)", 0.0, 25.0, float(c["WS10M_MAX"]), 0.1, key="wm" + k)
    ws_mean = s1.slider("متوسط سرعة الرياح (م/ث)", 0.0, 15.0, float(c["WS10M"]), 0.1, key="wa" + k)
    ws_lag = s1.slider("أقصى رياح أمس (م/ث)", 0.0, 25.0, float(c["WS10M_MAX_LAG1"]), 0.1, key="wl" + k)
    wd = s2.slider("اتجاه الرياح (درجة، من أين تهب)", 0, 360, int(c["WD10M"]), 5, key="wd" + k,
                   help="315° = شمالية غربية (الشمال) • 135° = جنوبية شرقية")
    t_max = s2.slider("أعلى حرارة (°م)", -5.0, 55.0, float(c["T2M_MAX"]), 0.5, key="tm" + k)
    rh = s2.slider("الرطوبة النسبية (%)", 0.0, 100.0, float(c["RH2M"]), 1.0, key="rh" + k)
    ps = s3.slider("تغيّر الضغط عن أمس (كيلوباسكال)", -1.5, 1.5, float(c["PS_CHG"]), 0.01, key="ps" + k)
    rain = s3.slider("أمطار آخر 3 أيام (مم)", 0.0, 50.0, float(c["PRECIP_3D"]), 0.5, key="rn" + k)
    gw = s3.slider("رطوبة التربة السطحية (0–1)", 0.0, 1.0, float(c["GWETTOP"]), 0.01, key="gw" + k)
    aod = st.slider("عكارة الجو أمس (AOD) — أهم عامل في النموذج", 0.0, 4.0, float(c["AOD_LAG1"]), 0.05,
                    key="ao" + k, help="أعلى من 1 يعني غباراً كثيفاً عالقاً بالأمس")

    doy = date.timetuple().tm_yday
    kw = dict(ws_max=ws_max, ws_mean=ws_mean, ws_max_lag1=ws_lag, wd_deg=wd, t_max=t_max, rh=rh, ps_chg=ps,
              precip3=rain, gwet=gw, aod_lag1=aod, doy=doy, lat=info[city]["lat"], lon=info[city]["lon"])
    x = dl.make_features(**kw)
    p = float(dl.gb_predict(model, x)[0])

    g1, g2 = st.columns([2, 3])
    with g1:
        risk_box(p)
        st.caption(f"حد التنبيه {THR:.0%} • الاحتمال الأساسي لأي يوم نحو 1%")
        modis = fds["cities"][city]["flag1"]["1"][date.month - 1]
        st.metric("مرجع MODIS: نسبة أيام الشهر بغبار كثيف (DOD>1)", f"{modis:.1f}%")
    with g2:
        # أثر كل عامل: الفرق بين الاحتمال الحالي والاحتمال عند إرجاع العامل لقيمته المعتادة
        base = {"ws_max": c["WS10M_MAX"], "ws_mean": c["WS10M"], "ws_max_lag1": c["WS10M_MAX_LAG1"],
                "wd_deg": c["WD10M"], "t_max": c["T2M_MAX"], "rh": c["RH2M"], "ps_chg": c["PS_CHG"],
                "precip3": c["PRECIP_3D"], "gwet": c["GWETTOP"], "aod_lag1": c["AOD_LAG1"]}
        names = {"ws_max": "أقصى رياح", "ws_mean": "متوسط الرياح", "ws_max_lag1": "رياح أمس", "wd_deg": "اتجاه الرياح",
                 "t_max": "الحرارة", "rh": "الرطوبة", "ps_chg": "تغيّر الضغط", "precip3": "الأمطار",
                 "gwet": "رطوبة التربة", "aod_lag1": "عكارة أمس"}
        effects = {}
        for key_, label in names.items():
            alt = dict(kw, **{key_: base[key_]})
            effects[label] = p - float(dl.gb_predict(model, dl.make_features(**alt))[0])
        eff = pd.Series(effects).sort_values()
        if eff.abs().max() < 1e-9:
            st.info("كل العوامل عند قيمها المعتادة. حرّك المنزلقات (جرّب عكارة الجو أمس) لترى أثر كل عامل.")
        lim = max(0.01, float(eff.abs().max()) * 1.15)
        fig = go.Figure(go.Bar(x=eff.values, y=eff.index, orientation="h",
                               marker_color=["#c92a2a" if v > 0 else "#2e9e5b" for v in eff.values]))
        fig.update_layout(title="ما الذي يرفع أو يخفض الاحتمال؟ (مقارنةً بالظروف المعتادة)", height=360,
                          xaxis=dict(tickformat="+.1%", zeroline=True, range=[-lim, lim]), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

# ===================================================================== استكشاف البيانات
with tab_explore:
    st.subheader("بيانات ناسا اليومية 2015–2024")
    ec = st.selectbox("المدينة", CITIES, format_func=city_label, key="ex_city")
    d = series[series["city"] == ec]
    fig = go.Figure()
    fig.add_scatter(x=d["date"], y=d["aod"], name="AOD اليومي", line=dict(color="#b8860b", width=1))
    fig.add_scatter(x=d["date"], y=d["p"], name="احتمال النموذج", yaxis="y2", line=dict(color="#1c7ed6", width=1), opacity=0.7)
    fig.add_hline(y=1.0, line_dash="dash", line_color="#c92a2a", annotation_text="عتبة العاصفة الغبارية (AOD = 1)")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"),
                      yaxis=dict(title="AOD"), yaxis2=dict(title="الاحتمال", overlaying="y", side="right", tickformat=".0%", range=[0, 1], showgrid=False),
                      xaxis=dict(rangeslider=dict(visible=True)))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        yr = series.groupby(["city", "year"])["dust"].sum().reset_index()
        fig = go.Figure()
        for city_ in CITIES:
            y_ = yr[yr["city"] == city_]
            fig.add_bar(x=y_["year"], y=y_["dust"], name=city_label(city_), visible=True if city_ == ec else "legendonly")
        fig.update_layout(barmode="group", title="أيام الغبار الكثيف في السنة (AOD ≥ 1)", height=380,
                          margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
    with c2:
        mm = series.groupby(["city", "year", "month"])["dust"].sum().groupby(["city", "month"]).mean().unstack()
        mm = mm.reindex(CITIES)
        fig = go.Figure(go.Heatmap(z=mm.values, x=dl.MONTHS_AR, y=[city_label(c) for c in mm.index],
                                   colorscale="YlOrBr", colorbar=dict(title="أيام/شهر")))
        fig.update_layout(title="متوسط أيام الغبار الكثيف شهرياً", height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("سجل MODIS الفضائي (2003–2022)")
    st.caption("نسبة أيام الشهر التي تجاوزت فيها العكارة الغبارية (DOD) العتبة المختارة، شبكة 0.2° فوق المملكة.")
    m1, m2 = st.columns(2)
    thr_opts = fds["thresholds"]
    thr_sel = m1.select_slider("شدة الغبار (عتبة DOD)", options=thr_opts, value="0.5")
    mon = m2.select_slider("الشهر", options=list(range(1, 13)), value=6, format_func=lambda i: dl.MONTHS_AR[i - 1])
    lats, lons, z = dl.modis_grid(fds, thr_sel, mon)
    fig = go.Figure(go.Heatmap(z=z, x=lons, y=lats, colorscale="YlOrBr", colorbar=dict(title="% من الأيام"),
                               hovertemplate="خط الطول %{x:.1f}  خط العرض %{y:.1f}<br>%{z:.1f}%<extra></extra>"))
    fig.add_scatter(x=[info[c]["lon"] for c in CITIES], y=[info[c]["lat"] for c in CITIES], mode="markers+text",
                    text=[city_label(c) for c in CITIES], textposition="top center",
                    marker=dict(color="#1c7ed6", size=8, line=dict(color="white", width=1)), showlegend=False)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(scaleanchor="x", title="خط العرض"),
                      xaxis=dict(title="خط الطول"))
    st.plotly_chart(fig, width="stretch")

# ===================================================================== أداء النموذج
with tab_perf:
    st.subheader("الأداء على سنة الاختبار 2024 (لم يرها النموذج أثناء التدريب)")
    mt = model["metrics"]
    names_ = {"gradient_boosting": "Gradient Boosting (المعتمد)", "random_forest": "Random Forest", "logistic": "انحدار لوجستي"}
    rows = [{"النموذج": names_[k], "ROC AUC": mt[k]["roc_auc"], "PR AUC": mt[k]["pr_auc"],
             "الدقة (Precision)": mt[k]["precision"], "الاستدعاء (Recall)": mt[k]["recall"], "F1": mt[k]["f1"]}
            for k in names_]
    rows.append({"النموذج": f"قاعدة الرياح فقط ({mt['wind_rule']['rule']})", "ROC AUC": None, "PR AUC": None,
                 "الدقة (Precision)": mt["wind_rule"]["precision"], "الاستدعاء (Recall)": mt["wind_rule"]["recall"],
                 "F1": mt["wind_rule"]["f1"]})
    st.dataframe(pd.DataFrame(rows).astype(object).fillna("—").astype(str), hide_index=True, width="stretch")
    gbm = mt["gradient_boosting"]
    st.caption(f"عدد الأيام-مدن في الاختبار: {gbm['n']:,} منها {gbm['positives']} يوم غبار كثيف. "
               "الأحداث نادرة، لذلك الدقة منخفضة نسبياً رغم قوة الترتيب (AUC).")

    p1, p2, p3 = st.columns(3)
    cm = gbm["confusion"]
    with p1:
        fig = go.Figure(go.Heatmap(z=[[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                                   x=["توقع: لا غبار", "توقع: غبار"], y=["فعلي: لا غبار", "فعلي: غبار"],
                                   text=[[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], texttemplate="%{text}",
                                   colorscale="Blues", showscale=False))
        fig.update_layout(title="مصفوفة الالتباس", height=340, margin=dict(l=10, r=10, t=40, b=10), yaxis_autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    with p2:
        fig = go.Figure()
        fig.add_scatter(x=model["roc"]["fpr"], y=model["roc"]["tpr"], name="النموذج", line=dict(color="#1c7ed6"))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="عشوائي", line=dict(dash="dash", color="gray"))
        fig.update_layout(title=f"منحنى ROC (AUC = {gbm['roc_auc']:.3f})", height=340, margin=dict(l=10, r=10, t=40, b=10),
                          xaxis_title="معدل الإنذار الكاذب", yaxis_title="معدل الاكتشاف", legend=dict(orientation="h", y=-0.35))
        st.plotly_chart(fig, width="stretch")
    with p3:
        imp = pd.DataFrame(model["importance"]).sort_values("perm_auc_drop")
        fig = go.Figure(go.Bar(x=imp["perm_auc_drop"], y=[dl.FEATURE_AR[f] for f in imp["feature"]], orientation="h",
                               marker_color="#e8590c"))
        fig.update_layout(title="أهمية العوامل (هبوط AUC عند خلطها)", height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

# ===================================================================== عن المشروع
with tab_about:
    st.markdown(f"""
### مصادر البيانات
- **NASA MODIS Aqua Deep Blue**: تكرار العواصف الغبارية الشهري 2003–2022 على شبكة 0.1° (Ginoux، 2025، GES DISC، doi:10.5067/0U8YH42HD3QK).
- **NASA POWER اليومية 2015–2024**: رياح ودرجة حرارة ورطوبة وضغط وأمطار وتربة (MERRA-2) وعكارة الهباء الجوي AOD من CERES SYN1deg، لتسع مدن.
- **Open-Meteo** (للتوقع المباشر فقط): توقعات الطقس وعكارة الجو من CAMS.

### كيف يعمل النموذج
- يوم الغبار الكثيف = متوسط AOD اليومي عند 550 نانومتر **≥ 1**.
- المدخلات: الرياح (اليوم وأمس واتجاهها)، الحرارة، الرطوبة، تغيّر الضغط، أمطار 3 أيام، رطوبة التربة، **عكارة الجو أمس**، الموسم، وموقع المدينة.
- Gradient Boosting (250 شجرة، عمق 3). دُرّب على 2015–2023 واختُبر على 2024. حد التنبيه {THR:.0%} يعظّم F1.

### حدود مهمة
- **ليس نشرة رسمية.** لتحذيرات الغبار: المركز الوطني للأرصاد.
- يغطي تسع مدن فقط؛ التنبؤ لموقع آخر يعني استنتاجاً خارج نطاق التدريب.
- في التوقع المباشر تأتي المدخلات من مصدر مختلف عن بيانات التدريب، فقد ينحرف الاحتمال قليلاً.
- العتبة المستخدمة صارمة (AOD ≥ 1)، فالغبار الأخف لا يُحتسب «عاصفة».

الكود والبيانات الأصلية: [tabrejmsc/SAdustapp](https://github.com/tabrejmsc/SAdustapp)
""")
