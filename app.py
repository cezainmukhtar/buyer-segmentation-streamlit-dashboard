import pandas as pd, plotly.express as px, streamlit as st

st.set_page_config(page_title="Parcl Buyer Segmentation", layout="wide")
ISO = {"USA":"USA","UK":"GBR","Canada":"CAN","Germany":"DEU","France":"FRA","Belgium":"BEL",
       "Mexico":"MEX","Australia":"AUS","Russia":"RUS","Denmark":"DNK"}
MIN_N = 30

@st.cache_data
def load():
    return pd.read_csv("clusters.csv")

df = load()

q90 = df.total_spend.quantile(0.90)

def brief_segment(r):
    if r.total_spend >= q90:
        return "Luxury buyers (top 10% spend)"
    if r.client_type == "Company":
        return "Corporate buyers"
    if r.country != "USA":
        return "Global buyers (non-USA)"
    return "Domestic individuals (other)"

df["brief_segment"] = df.apply(brief_segment, axis=1)
view = st.sidebar.radio("Segment view", ["Data-driven (clustering)", "Brief (rule-based)"])
if view.startswith("Brief"):
    df["segment"] = df["brief_segment"]


# ---------- sidebar filters (region -> country cascade) ----------
st.sidebar.header("Filters")
if st.sidebar.button("Reset filters"):
    for k in ("region", "country", "purpose", "ctype"):
        st.session_state.pop(k, None)
    st.rerun()
regions = sorted(df.region.unique())
sel_region = st.sidebar.multiselect("Region", regions, key="region")
pool = df[df.region.isin(sel_region)] if sel_region else df
sel_country = st.sidebar.multiselect("Country", sorted(pool.country.unique()), key="country")
sel_purpose = st.sidebar.multiselect("Acquisition purpose", sorted(df.acquisition_purpose.unique()), key="purpose")
sel_type = st.sidebar.multiselect("Client type", sorted(df.client_type.unique()), key="ctype")

f = df.copy()
if sel_region:  f = f[f.region.isin(sel_region)]
if sel_country: f = f[f.country.isin(sel_country)]
if sel_purpose: f = f[f.acquisition_purpose.isin(sel_purpose)]
if sel_type:    f = f[f.client_type.isin(sel_type)]

st.title("Buyer Segmentation & Investment Profiling")
st.caption("Segments were computed offline on all 2,000 clients (K-Prototypes, k=3). "
           "Filters change which clients are counted; they do NOT re-derive the segments.")
st.warning("Segment structure is weak (silhouette ≈ 0.07). Segments differ by purchase portfolio, "
           "not by purpose, financing, channel or demographics. Treat as descriptive.")
if view.startswith("Brief"):
    st.info("Rule-based view: Luxury = top 10% BY Spend, then Corporate = Company clients, "
            "then Global = non-USA, First-time buyers can't be identified, since every client owns 3+ units." )

if f.empty:
    st.info("No clients match these filters.")
    st.stop()
st.metric("Clients in view", f"{len(f):,}")

tab1, tab2, tab3, tab4 , tab5 = st.tabs(["Segmentation overview", "Investor behavior", "Geographic analysis", "Segment insights", "Inventory match"])

with tab1:
    cnt = f.segment.value_counts().rename_axis("segment").reset_index(name="clients")
    cnt["share_%"] = (cnt.clients / cnt.clients.sum() * 100).round(1)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.pie(cnt, names="segment", values="clients", title="Cluster distribution"), width='stretch')
    c2.dataframe(cnt, hide_index=True, width='stretch')
    small = cnt[cnt.clients < MIN_N]
    if not small.empty:
        st.warning(f"Small sample (<{MIN_N}) in: {', '.join(small.segment)}. Percentages are unstable.")

with tab2:
    a, b = st.columns(2)
    for col, title, holder in [("acquisition_purpose", "Stated purpose", a), ("loan_applied", "Loan applied", b)]:
        t = pd.crosstab(f.segment, f[col], normalize="index").mul(100).round(1).reset_index().melt("segment")
        holder.plotly_chart(px.bar(t, x="segment", y="value", color=col, barmode="stack", title=f"{title} by segment (%)"), width='stretch')
    t = pd.crosstab(f.segment, f.referral_channel, normalize="index").mul(100).round(1).reset_index().melt("segment")
    st.plotly_chart(px.bar(t, x="segment", y="value", color="referral_channel", barmode="stack", title="Referral channel by segment (%)"), width='stretch')
    st.plotly_chart(px.box(f, x="segment", y="total_spend", title="Total spend per client by segment (USD)"), width='stretch')
    st.caption("'Investment patterns' here = stated purpose, financing and realised purchases. No holding-period or resale data exists.")

with tab3:
    g = f.groupby("country").size().rename("clients").reset_index()
    g["iso"] = g.country.map(ISO)
    st.plotly_chart(px.choropleth(g, locations="iso", color="clients", hover_name="country", title="Clients by country"), width='stretch')
    t = pd.crosstab(f.country, f.segment).reset_index().melt("country", var_name="segment", value_name="clients")
    st.plotly_chart(px.bar(t, x="country", y="clients", color="segment", title="Segment mix by country (counts)"), width='stretch')
    if (f.country == "USA").any():
        us = f[f.country == "USA"].groupby("region").size().sort_values(ascending=False).head(15).reset_index(name="clients")
        st.plotly_chart(px.bar(us, x="region", y="clients", title="Top US states"), width='stretch')

with tab4:
    num = ["age", "n_units", "total_spend", "avg_price", "avg_ppsf", "office_share", "satisfaction_score"]
    st.subheader("Descriptive statistics per segment (means)")
    st.dataframe(f.groupby("segment")[num].mean().round(2), width='stretch')
    st.subheader("Medians")
    st.dataframe(f.groupby("segment")[num].median().round(2), width='stretch')
    st.subheader("Suggested use (hypotheses to test, not proven)")
    if not view.startswith("Brief"):
        st.markdown(
        "- **High-volume buyers**: most units and spend; test portfolio/bundle offers.\n"
        "- **Apartment-only buyers**: no office purchases; test residential-focused campaigns.\n"
        "- **Office-mix buyers**: ~1/3 of units are offices; test commercial-inventory outreach.")

with tab5:
    inv = pd.read_csv("inventory_summary.csv")
    st.subheader("Unsold inventory")
    st.dataframe(inv, hide_index=True, width="stretch")
    st.subheader("office share of purchases, by segment (%)")
    st.dataframe(f.groupby("segment").office_share.mean().mul(100).round(1), width="stretch")
    pct = inv.loc[inv.unit_category == "Office", "available_units"].sum() / inv.available_units.sum() * 100
    st.caption(f"Office are{pct:.1f}% of unsoold units. Compare with each segment's office share.")
