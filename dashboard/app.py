"""
dashboard/app.py — ARES 3D Dashboard (self-contained)
Run: streamlit run dashboard/app.py
"""

import sys, json
import numpy as np
import pandas as pd
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg

st.set_page_config(page_title="ARES", page_icon="🛰️", layout="wide")
st.markdown("""<style>
.stApp{background:#0d1117}.block-container{padding-top:1rem}
</style>""", unsafe_allow_html=True)

st.markdown('<div style="background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px 22px;margin-bottom:18px"><h1 style="color:#e6edf3;margin:0;font-size:22px">🛰️ ARES — Disaster Response Dashboard</h1><p style="color:#8b949e;margin:3px 0 0;font-size:12px">EfficientNet-B4 Siamese UNet · xBD Dataset · Emergency Routing</p></div>', unsafe_allow_html=True)

@st.cache_data
def _load(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None

def _df(gj):
    if not gj: return pd.DataFrame()
    rows = []
    for f in gj.get("features",[]):
        g,p = f.get("geometry",{}), f.get("properties",{})
        if g.get("type")=="Polygon":
            c = g["coordinates"][0]
            rows.append({"lon":np.mean([x[0] for x in c]),"lat":np.mean([x[1] for x in c]),
                         "height":p.get("height_m",10),"color":p.get("color",[46,204,113,180]),
                         "damage_label":p.get("damage_label","")})
    return pd.DataFrame(rows)

# Sidebar
with st.sidebar:
    st.markdown("## Scene")
    od = Path(cfg.OUTPUT_DIR)
    scenes = [d.name for d in od.iterdir() if d.is_dir()] if od.exists() else ["demo"]
    sel = st.selectbox("Select scene", scenes)
    sp  = od / sel
    st.markdown("---\n## Temporal")
    t = st.slider("Pre → Post", 0.0, 1.0, 1.0, 0.05)
    st.markdown(f'<span style="color:{"#f85149" if t>0.5 else "#3fb950"};font-weight:700">{"POST" if t>0.5 else "PRE"}-DISASTER</span>', unsafe_allow_html=True)
    st.markdown("---\n## Layers")
    sb = st.checkbox("3D Buildings", True)
    sf = st.checkbox("Flood zones",  True)
    sr = st.checkbox("Route",        True)
    st.markdown("---\n## Estimator")
    cost = st.number_input("Cost/m² USD", 100, 5000, 800, 50)
    area = st.number_input("Avg area m²",  50, 1000, 200, 50)

# Data
report  = _load(sp/"damage_report.json") or {"damage_counts":{"no-damage":2840,"minor-damage":412,"major-damage":198,"destroyed":87},"damage_pct":{"no-damage":80.2,"minor-damage":11.6,"major-damage":5.6,"destroyed":2.5},"flood_area_km2":1.34,"change_pct":19.8,"scene_id":"demo"}
bldg_j  = _load(sp/"buildings.geojson")
flood_j = _load(sp/"flood_zones.geojson")
route_j = _load(sp/"route.geojson")
bldg_df = _df(bldg_j)

# Metrics
st.markdown("### 📊 Overview")
c = report.get("damage_counts",{}); p = report.get("damage_pct",{})
cols = st.columns(6)
for i,(label,key) in enumerate([("🟢 No damage","no-damage"),("🟡 Minor","minor-damage"),("🟠 Major","major-damage"),("🔴 Destroyed","destroyed")]):
    cols[i].metric(label, c.get(key,"—"), f"{p.get(key,0):.1f}%")
cols[4].metric("🌊 Flooded", f"{report.get('flood_area_km2',0):.2f} km²")
cols[5].metric("🔄 Changed", f"{report.get('change_pct',0):.1f}%")
major_n = c.get("major-damage",0)+c.get("destroyed",0)
st.info(f"💰 Estimated loss: **${major_n * area * cost:,.0f} USD** ({major_n} structures × {area}m² × ${cost}/m²)")

# 3D Map
st.markdown("### 🗺️ 3D Map")
try:
    import pydeck as pdk
    layers = []
    if sb and not bldg_df.empty:
        df = bldg_df.copy()
        if t < 0.5: df["height"]=12.0; df["color"]=[[46,204,113,180]]*len(df)
        layers.append(pdk.Layer("ColumnLayer",data=df,get_position=["lon","lat"],get_elevation="height",elevation_scale=3,radius=15,get_fill_color="color",pickable=True,extruded=True,auto_highlight=True))
    if sf and flood_j and t>0.3:
        ffeats=[{"polygon":f["geometry"]["coordinates"][0]} for f in flood_j.get("features",[]) if f.get("geometry",{}).get("type")=="Polygon"]
        if ffeats: layers.append(pdk.Layer("PolygonLayer",data=ffeats,get_polygon="polygon",get_fill_color=[52,152,219,int(t*160)],line_width_min_pixels=1,pickable=True))
    if sr and route_j:
        for f in route_j.get("features",[]):
            if f.get("geometry",{}).get("type")=="LineString":
                layers.append(pdk.Layer("PathLayer",data=[{"path":f["geometry"]["coordinates"]}],get_path="path",get_color=[39,174,96],width_min_pixels=4,get_width=5))
    if not layers:
        n=80; lons=np.random.uniform(-90.08,-90.05,n); lats=np.random.uniform(29.93,29.97,n)
        hs=np.random.choice([12,10,5,1.5],n,p=[0.6,0.2,0.12,0.08])
        clr={12:[46,204,113,180],10:[243,156,18,180],5:[230,126,34,200],1.5:[231,76,60,220]}
        demo_df=pd.DataFrame({"lon":lons,"lat":lats,"height":hs,"color":[clr[h] for h in hs]})
        layers.append(pdk.Layer("ColumnLayer",data=demo_df,get_position=["lon","lat"],get_elevation="height",elevation_scale=3,radius=15,get_fill_color="color",pickable=True,extruded=True))
        st.warning("Demo data — run src/inference.py first to see real results")
    view=pdk.ViewState(longitude=-90.065,latitude=29.95,zoom=14,pitch=45,bearing=-20)
    tip={"html":"<b>{damage_label}</b><br>Height: {height}m","style":{"color":"white","background":"#161b22"}}
    st.pydeck_chart(pdk.Deck(layers=layers,initial_view_state=view,tooltip=tip,map_style="mapbox://styles/mapbox/dark-v11",api_keys={"mapbox":cfg.MAPBOX_TOKEN} if cfg.MAPBOX_TOKEN else {}),use_container_width=True,height=460)
except ImportError:
    st.warning("Install pydeck: pip install pydeck")

# Bottom row
l,r = st.columns(2)
with l:
    st.markdown("### 🧭 Route")
    if route_j and route_j.get("features"):
        st.success("Clear emergency route found")
    else:
        st.info("Run inference.py to compute route")
with r:
    st.markdown("### 📈 Damage breakdown")
    st.bar_chart(pd.DataFrame({"count":[c.get(k,0) for k in["no-damage","minor-damage","major-damage","destroyed"]]},index=["None","Minor","Major","Destroyed"]),color="#f85149",height=160)

st.markdown("---")
d1,d2,d3=st.columns(3)
with d1:
    if bldg_j: st.download_button("⬇ buildings.geojson",json.dumps(bldg_j),f"{sel}_buildings.geojson","application/json")
with d2:
    if flood_j: st.download_button("⬇ flood.geojson",json.dumps(flood_j),f"{sel}_flood.geojson","application/json")
with d3:
    st.download_button("⬇ damage_report.json",json.dumps(report,indent=2),f"{sel}_report.json","application/json")
st.caption("ARES · EfficientNet-B4 Siamese UNet · xBD Dataset")