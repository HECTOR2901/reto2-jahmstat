# =====================================================================
# DATA LEAGUE 2026 - RETO 2 - Equipo JAHMStat
# app.py: tablero para el gestor comercial (Streamlit).
#   streamlit run app.py
# Requiere haber corrido antes:  python preparar.py ..   (crea artefactos/)
# =====================================================================
import io
import os
 
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
 
import motor as M
 
ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artefactos")
 
# ---- Paleta amarilla y blanca
AMARILLO, NARANJA, AQUA, GRIS = "#eab308", "#f47230", "#00b894", "#9aa5b1"
TINTA, SUAVE = "#1f2937", "#64748b"
ESCALA_TASA = [[0.0, "#fffdf5"], [0.25, "#fef3c7"], [0.45, "#fde68a"],
               [0.7, "#facc15"], [1.0, "#eab308"]]
ESCALA_MATRIZ = [[0.0, "#b91c1c"], [0.25, "#ef4444"], [0.5, "#fef08a"],
                 [0.75, "#86efac"], [1.0, "#15803d"]]
COLOR_METODO = {"Línea base (misma tasa para todos)": GRIS,
                "Solo histórico por perfil": AQUA,
                "Modelo JAHMStat (mezcla)": AMARILLO}
MESES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
mes_es = lambda f, anio=True: (lambda d: MESES_ES[d.month - 1] + (f" {d.year}" if anio else ""))(pd.to_datetime(f))
 
st.set_page_config(page_title="Radar de desembolsos · JAHMStat", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(f"""
<style>
  .block-container {{padding-top: 2.8rem; padding-bottom: 0.5rem; max-width: 100%;}}
  h1, h2, h3 {{color: {TINTA};}}
  [data-testid="stMain"] h2 {{font-size: 2.15rem !important; margin-bottom: 0.45rem !important;}}
  [data-testid="stMain"] h3 {{font-size: 1.7rem !important;}}
  [data-testid="stSidebar"] {{background: #d1d5db !important; color: #1f2937 !important;}}
  [data-testid="stSidebar"][aria-expanded="false"] {{
      width: 0 !important; min-width: 0 !important; max-width: 0 !important;
      flex-basis: 0 !important; overflow: hidden !important;
  }}
  [data-testid="stSidebar"][aria-expanded="true"] {{
      position: relative !important; z-index: 1 !important; top: auto !important; left: auto !important;
      width: 300px !important; min-width: 0 !important; max-width: 300px !important;
      flex-grow: 0 !important; flex-shrink: 0 !important; flex-basis: 300px !important;
      height: 100vh !important; transform: none !important;
      overflow: hidden !important;
  }}
  [data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarContent"] {{
      width: 300px !important; min-width: 300px !important; max-width: 300px !important;
      height: 100vh !important; overflow-y: auto !important;
  }}
  [data-testid="stSidebar"] * {{color: #1f2937 !important;}}
  [data-testid="stSidebar"] h2 {{
      box-sizing: border-box; padding: 0.65rem 0.75rem; border-left: 5px solid {AMARILLO};
      border-radius: 8px; background: #f8fafc; color: {TINTA} !important;
      font-size: 1.3rem !important; line-height: 1.25 !important;
  }}
  [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
      color: #1f2937 !important; font-size: 1.15rem !important; font-weight: 700 !important;
  }}
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{
      color: #374151 !important; font-size: 1.05rem !important; font-weight: 600 !important;
      line-height: 1.45 !important;
  }}
  [data-testid="stSidebar"] [role="radiogroup"]:not([aria-label="Sección"]) label p {{
      font-size: 1.15rem !important; font-weight: 700 !important; line-height: 1.35 !important;
  }}
  [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.stRadio [role="radiogroup"][aria-label="Sección"]),
  [data-testid="stSidebar"] .stRadio:has([role="radiogroup"][aria-label="Sección"]) {{width: 100%;}}
  [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] {{
      box-sizing: border-box; flex: 0 0 calc(100% + 84px);
      width: calc(100% + 84px); margin-left: -42px; align-items: stretch;
  }}
  [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] label {{
      box-sizing: border-box; display: flex; align-self: stretch; width: 100%;
      min-height: 68px; margin: 6px 0; padding: 12px 16px; line-height: 1.15;
      color: #1f2937 !important; font-size: 1.4rem; font-weight: 700;
      border: 2px solid #cbd5e1; border-left-width: 9px; border-radius: 8px;
      background: #f1f5f9; box-shadow: 0 2px 7px rgba(0,0,0,0.2);
      transition: background 0.15s ease, border-color 0.15s ease, transform 0.15s ease;
  }}
  [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] label * {{
      color: #1f2937 !important;
  }}
  [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] label p {{
      margin: 0 !important; font-size: 1.4rem !important; font-weight: 700 !important;
      line-height: 1.2 !important;
  }}
  [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] label:hover {{
      background: #e2e8f0; border-color: #94a3b8; transform: translateX(2px);
  }}
  [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] label:has(input:checked) {{
      background: #e2e8f0; border: 3px solid #64748b; border-left-width: 10px;
      box-shadow: inset 5px 0 0 #475569, 0 3px 9px rgba(0,0,0,0.28);
  }}
  [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] input {{accent-color: #475569;}}
  [data-testid="stSidebar"] hr {{border-color: #9ca3af;}}
  [data-testid="stMetric"] {{background: #fffcf0; border-left: 5px solid {AMARILLO};
      border-radius: 10px; padding: 0.55rem 0.9rem;}}
  [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{
      color: {TINTA} !important; font-size: 2.25rem !important; line-height: 1.2 !important;
  }}
  [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {{
      color: #374151 !important; font-size: 1.2rem !important; font-weight: 700 !important;
      line-height: 1.3 !important;
  }}
  [data-testid="stMain"] [data-testid="stWidgetLabel"] p {{
      color: #1f2937 !important; font-size: 1.2rem !important; font-weight: 700 !important;
  }}
  [data-testid="stMain"] [role="radiogroup"] label p {{
      font-size: 1.2rem !important; font-weight: 700 !important; line-height: 1.4 !important;
  }}
  [data-testid="stMain"] [data-testid="stMarkdownContainer"] p {{
      color: #1f2937 !important; font-size: 1.1rem !important; font-weight: 600 !important;
      line-height: 1.55 !important;
  }}
  [data-testid="stMain"] [data-testid="stCaptionContainer"],
  [data-testid="stMain"] [data-testid="stCaptionContainer"] * {{
      color: #374151 !important; font-size: 1.05rem !important; font-weight: 600 !important;
      line-height: 1.45 !important;
  }}
  [data-testid="stMain"] [role="tab"] {{color: #374151 !important; font-size: 1.15rem !important;
      font-weight: 700 !important;}}
  [data-testid="stMain"] button {{font-size: 1.05rem !important; font-weight: 700 !important;}}
  [data-testid="stDataFrame"] [role="gridcell"],
  [data-testid="stDataFrame"] [role="columnheader"] {{
      font-size: 1.05rem !important; font-weight: 600 !important;
  }}
  .nota {{color: #1f2937; font-size: 1.1rem; font-weight: 700; line-height: 1.55; margin-top: -0.3rem;}}
  .chip {{display:inline-block; background:#fef3c7; color:{TINTA}; border-radius:12px;
      padding:3px 11px; font-size:0.95rem; font-weight:600; margin-right:6px;}}
  @media (max-width: 760px) {{
    [data-testid="stAppViewContainer"] {{flex-direction:column !important;}}
    .block-container {{padding:1.35rem 0.8rem 1rem !important;}}
    [data-testid="stSidebar"][aria-expanded="true"] {{
        position:relative !important; width:100% !important; min-width:0 !important;
        max-width:100% !important; flex:0 0 auto !important; height:auto !important;
        overflow:visible !important;
    }}
    [data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarContent"] {{
        width:100% !important; min-width:0 !important; max-width:100% !important;
        height:auto !important; max-height:none !important; overflow:visible !important;
    }}
    [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] {{
        display:grid !important; grid-template-columns:repeat(2,minmax(0,1fr)) !important;
        flex:0 0 100% !important; width:100% !important; margin-left:0 !important; gap:6px !important;
    }}
    [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] label {{
        width:100% !important; min-height:52px !important; margin:0 !important;
        padding:8px 10px !important; font-size:1.05rem !important;
    }}
    [data-testid="stSidebar"] [role="radiogroup"][aria-label="Sección"] label p {{
        font-size:1.05rem !important; line-height:1.2 !important;
    }}
    [data-testid="stMain"] {{width:100% !important; min-width:0 !important;}}
    [data-testid="stMain"] h2 {{font-size:1.6rem !important;}}
    [data-testid="stMain"] h3 {{font-size:1.3rem !important;}}
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p {{
        font-size:1rem !important; line-height:1.5 !important;
    }}
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [role="radiogroup"] label p {{
        font-size:1.05rem !important; line-height:1.35 !important;
    }}
    [data-testid="stMetric"] {{padding:0.6rem 0.75rem !important;}}
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{
        font-size:1.8rem !important;
    }}
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {{
        font-size:1rem !important;
    }}
    [data-testid="stMain"] [role="tab"] {{font-size:1rem !important;}}
    [data-testid="stHorizontalBlock"] {{
        flex-wrap:wrap !important; gap:0.7rem !important;
    }}
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
        flex:1 1 100% !important; width:100% !important; min-width:100% !important;
    }}
    [data-testid="stDataFrame"] [role="gridcell"],
    [data-testid="stDataFrame"] [role="columnheader"] {{font-size:0.95rem !important;}}
    [data-testid="stPlotlyChart"] .xtick text,
    [data-testid="stPlotlyChart"] .ytick text,
    [data-testid="stPlotlyChart"] .legend text,
    [data-testid="stPlotlyChart"] .g-xtitle text,
    [data-testid="stPlotlyChart"] .g-ytitle text {{font-size:12px !important;}}
    [data-testid="stPlotlyChart"] .matrix-tasa {{font-size:18px !important;}}
    [data-testid="stPlotlyChart"] .matrix-perfil {{font-size:13px !important;}}
    [data-testid="stPlotlyChart"] .matrix-creditos {{display:none !important;}}
  }}
</style>""", unsafe_allow_html=True)
 
 
def nota(texto):
    st.markdown(f"<div class='nota'>{texto}</div>", unsafe_allow_html=True)
 
 
def estilo(fig, alto):
    fig.update_layout(height=alto, margin=dict(l=8, r=8, t=28, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#1f2937", size=17),
                      legend=dict(orientation="h", y=1.1, x=0, title=None))
    fig.update_xaxes(gridcolor="#e5e9f0", zerolinecolor="#cbd5e1")
    fig.update_yaxes(gridcolor="#e5e9f0", zerolinecolor="#cbd5e1")
    return fig
 
 
# ---------------------------------------------------------------------
# Carga de artefactos (precalculados por preparar.py)
# ---------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    return joblib.load(os.path.join(ART, "modelo.joblib"))
 
 
@st.cache_data
def cargar_tablas():
    leer = lambda f, **k: pd.read_csv(os.path.join(ART, f), **k)
    return {
        "perfiles": leer("perfiles_corte.csv"),
        "clientes": leer("clientes_corte.csv.gz"),
        "val_res": leer("validacion_resumen.csv"),
        "val_perf": leer("validacion_perfiles.csv"),
        "captura": leer("captura.csv"),
        "sesgos": leer("sesgos.csv"),
        "importancia": leer("importancia.csv"),
        "rasgos": leer("rasgos_perfiles.csv"),
        "niveles": leer("niveles_mes.csv"),
    }
 
 
if not os.path.exists(os.path.join(ART, "modelo.joblib")):
    st.error("No encuentro los artefactos. Corre primero:  `python preparar.py ..`")
    st.stop()
 
art = cargar_modelo()
T = cargar_tablas()
 
if "corte" not in st.session_state:
    st.session_state.corte = {"nombre": f"Corte {art['fecha_corte']} (prueba.csv)",
                              "perfiles": T["perfiles"], "clientes": T["clientes"]}
corte = st.session_state.corte
 
# ---------------------------------------------------------------------
# Barra lateral: navegación + controles globales
# ---------------------------------------------------------------------
SECCIONES = ["🏠 Resumen", "📞 ¿A quién llamar?", "🎛️ Escenarios", "✅ Validación",
             "💡 Explicaciones", "🔄 Actualizar datos"]
niv = T["niveles"]
ESCENARIOS = {"Octubre base (envío Kaggle)": M.NIVEL_OCTUBRE,
              "Mes tranquilo (como may-jun)": round(niv.NIVEL_PERFILES.iloc[:2].mean(), 3),
              "Campaña fuerte (como julio)": round(niv.NIVEL_PERFILES.iloc[2], 3),
              "Personalizado": None}
if "escenario_nivel_activo" not in st.session_state:
    st.session_state["escenario_nivel_activo"] = next(iter(ESCENARIOS))
if "nivel_personalizado_activo" not in st.session_state:
    st.session_state["nivel_personalizado_activo"] = M.NIVEL_OCTUBRE


def guardar_escenario_nivel():
    st.session_state["escenario_nivel_activo"] = st.session_state["_escenario_nivel"]


def guardar_nivel_personalizado():
    st.session_state["nivel_personalizado_activo"] = st.session_state["_nivel_personalizado"]


esc = st.session_state["escenario_nivel_activo"]
nivel = (st.session_state["nivel_personalizado_activo"] if ESCENARIOS[esc] is None
         else ESCENARIOS[esc])
ref_txt = " · ".join(f"{mes_es(f, False)} {v:.3f}" for f, v in zip(niv.FECHA, niv.NIVEL_PERFILES))
with st.sidebar:
    st.markdown("## 📈 Radar de desembolsos")
    st.caption("Equipo JAHMStat · Data League 2026 · Reto 2")
    seccion = st.radio("Sección", SECCIONES, label_visibility="collapsed")
    st.divider()
    peso = st.slider("Peso del modelo vs. histórico", 0.0, 1.0, M.PESO_MODELO, 0.05,
                     help="0 = solo histórico por perfil; 1 = solo modelo de clientes. El envío usa 0.5.")
    st.divider()
    st.caption(f"Datos en uso: {corte['nombre']}")
 
 
def aplicar_escenario(perf, cli, nivel, peso):
    perf = perf.copy()
    perf["FORMA"] = peso * perf.FORMA_MODELO + (1 - peso) * perf.FORMA_HIST
    perf["TASA_ESTIMADA"] = perf.FORMA * nivel
    perf["CREDITOS_ESPERADOS"] = perf.TASA_ESTIMADA * perf.N_CLIENTES
    perf["PRIORIDAD"] = perf.TASA_ESTIMADA.rank(ascending=False, method="first").astype(int)
    cli = cli.copy()
    media = cli.groupby("ID_PERFIL").PROB_MODELO.mean()
    factor = perf.set_index("ID_PERFIL").TASA_ESTIMADA / media
    cli["PROB_AJUSTADA"] = (cli.PROB_MODELO * cli.ID_PERFIL.map(factor)).clip(0, 1)
    return perf, cli
 
 
perf, cli = aplicar_escenario(corte["perfiles"], corte["clientes"], nivel, peso)
total_cli = int(perf.N_CLIENTES.sum())
total_cred = perf.CREDITOS_ESPERADOS.sum()
cap = T["captura"].groupby("PCT_CLIENTES").PCT_DESEMBOLSOS.mean().reset_index()
c20 = cap.loc[cap.PCT_CLIENTES == 20, "PCT_DESEMBOLSOS"].iloc[0]
 
 
def matriz(perf, alto):
    # fila 0 = avance <25% (Plotly la dibuja abajo), fila 3 = avance >=65% (arriba)
    z = perf.TASA_ESTIMADA.to_numpy(dtype=float).reshape(4, 5)
    ids = perf.ID_PERFIL.to_numpy(dtype=object).reshape(4, 5)
    n = perf.N_CLIENTES.to_numpy(dtype=float).reshape(4, 5)
    cr = perf.CREDITOS_ESPERADOS.to_numpy(dtype=float).reshape(4, 5)
    txt = [[
        f"<b><span class='matrix-tasa' style='font-size:23px;color:"
        f"{'#ffffff' if z[i, j] >= 0.25 else TINTA}'>"
        f"{z[i, j]:.1%}</span></b><br>"
        f"<b><span class='matrix-perfil' style='font-size:17px;color:"
        f"{'#ffffff' if z[i, j] >= 0.25 else TINTA}'>"
        f"{ids[i, j]}</span></b><br>"
        f"<b><span class='matrix-creditos' style='font-size:17px;color:"
        f"{'#ffffff' if z[i, j] >= 0.25 else TINTA}'>"
        f"{cr[i, j]:,.0f} créd.</span></b>"
        for j in range(5)] for i in range(4)]
    custom = np.dstack([ids, n, cr])
    fig = go.Figure(go.Heatmap(
        z=z, x=M.TRAMOS_SOW, y=M.TRAMOS_AVANCE, text=txt, texttemplate="%{text}",
        textfont=dict(size=23, color=TINTA), colorscale=ESCALA_MATRIZ, zmin=0.08, zmax=0.30, xgap=4, ygap=4,
        customdata=custom,
        hovertemplate="<b>%{customdata[0]}</b> · %{y} · %{x}<br>Tasa: %{z:.1%}<br>"
                      "Clientes: %{customdata[1]:,}<br>Créditos esperados: %{customdata[2]:,.0f}<extra></extra>",
        colorbar=dict(tickformat=".0%", title=dict(text="Tasa"), thickness=14)))
    estilo(fig, alto)
    fig.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      xaxis_title="<b>Participación de la entidad en la deuda del cliente (SOW) →</b>",
                      yaxis_title="Avance de cuotas pagadas →", margin=dict(l=8, r=8, t=8, b=32))
    fig.update_xaxes(side="bottom", showgrid=False, tickfont=dict(size=17, color=TINTA),
                     title_font=dict(color="#111827", size=19))
    fig.update_yaxes(showgrid=False, tickfont=dict(size=17, color=TINTA),
                     title_font=dict(color="#111827", size=18))
    return fig
 
 
# =====================================================================
# 1. Resumen
# =====================================================================
if seccion == SECCIONES[0]:
    st.markdown("## ¿Cuántos créditos de consumo esperar el próximo mes, por perfil?")
    mejor = perf.sort_values("TASA_ESTIMADA", ascending=False).iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Clientes en el corte", f"{total_cli:,}")
    c2.metric("Créditos esperados", f"{total_cred:,.0f}")
    c3.metric("Tasa global implícita", f"{total_cred / total_cli:.1%}")
 
    izq, der = st.columns([1.45, 1], gap="medium")
    with izq:
        st.markdown("### Matriz de perfiles: tasa estimada de desembolso")
        st.plotly_chart(matriz(perf, 560), width="stretch")
        st.markdown(
            f"<div style='background:#fffcf0;border-left:8px solid {AMARILLO};border-radius:10px;"
            "padding:16px 22px;margin:12px 0;text-align:center'>"
            "<div style='font-size:1.35rem;font-weight:700;color:#374151'>Perfil más propenso</div>"
            f"<div style='font-size:3rem;font-weight:800;color:{TINTA};line-height:1.2'>"
            f"{mejor.ID_PERFIL} · {mejor.TASA_ESTIMADA:.1%}</div></div>",
            unsafe_allow_html=True,
        )
    with der:
        t1, t2 = st.tabs(["Ranking de prioridad", "Créditos por perfil"])
        with t1:
            orden = st.radio("Ordenar por", ["Tasa estimada", "Créditos esperados"], horizontal=True,
                             help="Tasa = qué tan propenso es cada cliente del perfil. "
                                  "Créditos = cuántos desembolsos aporta el perfil (tasa × clientes).")
            col_orden = "TASA_ESTIMADA" if orden == "Tasa estimada" else "CREDITOS_ESPERADOS"
            tabla = perf.assign(TRAMO_AVANCE=perf.TRAMO_AVANCE.str.replace("Avance ", ""),
                                TRAMO_SOW=perf.TRAMO_SOW.str.replace("SOW ", "")).sort_values(col_orden, ascending=False).assign(
                PRIORIDAD=lambda d: range(1, len(d) + 1))[
                ["PRIORIDAD", "ID_PERFIL", "TRAMO_AVANCE", "TRAMO_SOW", "N_CLIENTES", "TASA_ESTIMADA",
                 "CREDITOS_ESPERADOS"]]
            st.dataframe(tabla, hide_index=True, width="stretch", height=455,
                         column_config={
                             "PRIORIDAD": st.column_config.NumberColumn("#", width="small"),
                             "ID_PERFIL": st.column_config.TextColumn("Perfil", width="small"),
                             "TRAMO_AVANCE": "Avance", "TRAMO_SOW": "SOW",
                             "TASA_ESTIMADA": st.column_config.ProgressColumn(
                                 "Tasa", format="percent", min_value=0,
                                 max_value=float(perf.TASA_ESTIMADA.max())),
                             "CREDITOS_ESPERADOS": st.column_config.NumberColumn("Créditos", format="%.0f"),
                             "N_CLIENTES": st.column_config.NumberColumn("Clientes", format="%d", width="small")})
        with t2:
            d = perf.sort_values("CREDITOS_ESPERADOS")
            fig = px.bar(d, x="CREDITOS_ESPERADOS", y="ID_PERFIL", orientation="h",
                         color="TASA_ESTIMADA", color_continuous_scale=ESCALA_TASA, range_color=(0.08, 0.30),
                         hover_data={"TASA_ESTIMADA": ":.1%", "N_CLIENTES": ":,", "CREDITOS_ESPERADOS": ":,.0f"},
                         labels={"CREDITOS_ESPERADOS": "Créditos esperados", "ID_PERFIL": "",
                                 "TASA_ESTIMADA": "Tasa"})
            estilo(fig, 470).update_coloraxes(colorbar=dict(tickformat=".0%", thickness=12))
            st.plotly_chart(fig, width="stretch")
        envio = perf[["ID_PERFIL", "TASA_ESTIMADA"]].round(5)
        st.download_button("⬇️ Descargar tasas por perfil (formato de envío)", envio.to_csv(index=False),
                           "tasas_perfil.csv", "text/csv", width="stretch")
 
# =====================================================================
# 2. ¿A quién llamar?
# =====================================================================
elif seccion == SECCIONES[1]:
    st.markdown("## Lista de clientes a contactar")
    a, b = st.columns([1, 3], gap="medium")
    with a:
        n_llamadas = st.number_input("Llamadas disponibles este mes", 100, total_cli, min(5000, total_cli), 100)
        perfiles_sel = st.multiselect("Limitar a perfiles", M.IDS, default=[], placeholder="Todos")
        excluir_100 = st.checkbox("Excluir SOW = 100 (ya tienen toda su deuda con nosotros)")
    base = cli if not perfiles_sel else cli[cli.ID_PERFIL.isin(perfiles_sel)]
    if excluir_100:
        base = base[base.SOW_ENT < 100]
    top = base.sort_values("PROB_AJUSTADA", ascending=False).head(int(n_llamadas))
    esperado = top.PROB_AJUSTADA.sum()
    azar = len(top) * base.PROB_AJUSTADA.mean()
    with b:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Clientes en la lista", f"{len(top):,}")
        k2.metric("Desembolsos esperados", f"{esperado:,.0f}", f"{esperado - azar:+,.0f} vs. llamar al azar")
        k3.metric("Efectividad de ESTA lista", f"{esperado / max(len(top), 1):.1%}",
                  f"al azar: {base.PROB_AJUSTADA.mean():.1%}", delta_color="off",
                  help="Estimación del modelo: de cada 100 clientes de esta lista, cuántos desembolsarían.")
        k4.metric("Validado: top 20% de clientes", f"capta {c20:.0%}", "de los desembolsos (azar: 20%)",
                  delta_color="off", help="Resultado real en la validación histórica (mes fuera de muestra).")
        nota(f"<b>Cómo leerlo:</b> {esperado / max(len(top), 1):.1%} es la tasa esperada dentro de esta lista de "
             f"{len(top):,} llamadas. {c20:.0%} es otra cosa: en meses pasados, el 20% de clientes con mayor "
             f"probabilidad concentró el {c20:.0%} de todos los desembolsos reales.")
    mostrar = top[["ID_REGISTRO", "ID_PERFIL", "PROB_AJUSTADA", "EDAD", "INGRESO", "AVANCE_CUO_TOT",
                   "SOW_ENT", "SALDO_VIGENTE", "NRO_CREDITOS_ACTUAL_ENT", "PEOR_CALIFICACION_RCC_ULT12M"]]
    st.dataframe(mostrar, hide_index=True, width="stretch", height=520,
                 column_config={"PROB_AJUSTADA": st.column_config.ProgressColumn(
                     "Prob. de desembolso", format="percent", min_value=0, max_value=1),
                     "ID_REGISTRO": "Cliente", "ID_PERFIL": "Perfil",
                     "PEOR_CALIFICACION_RCC_ULT12M": "Peor calificación SBS 12m"})
    d1, d2 = st.columns([1, 3])
    d1.download_button("⬇️ Descargar lista para el equipo comercial", mostrar.to_csv(index=False),
                       "lista_contacto.csv", "text/csv", width="stretch")
    with d2:
        nota("Revisar calificación SBS antes de ofrecer. La lista no reemplaza la evaluación crediticia.")
 
# =====================================================================
# 3. Escenarios
# =====================================================================
elif seccion == SECCIONES[2]:
    st.markdown("## Simulador de escenarios")
    st.radio("Nivel general de demanda", list(ESCENARIOS),
             index=list(ESCENARIOS).index(esc), key="_escenario_nivel",
             on_change=guardar_escenario_nivel)
    if ESCENARIOS[esc] is None:
        st.slider("Nivel (promedio de las 20 tasas)", 0.10, 0.40,
                  st.session_state["nivel_personalizado_activo"], 0.002, format="%.3f",
                  key="_nivel_personalizado", on_change=guardar_nivel_personalizado)
    st.caption(f"Nivel activo: **{nivel:.3f}** (promedio simple de las 20 tasas). Histórico: {ref_txt}.")
    nota("La <b>forma</b> (qué perfil desembolsa más) es estable mes a mes; lo que cambia es el <b>nivel</b> "
         "general (julio fue atípico, +50%).")
    filas = []
    for nombre, nv in list(ESCENARIOS.items())[:3] + [("▶ Escenario activo", nivel)]:
        p_, _ = aplicar_escenario(corte["perfiles"], corte["clientes"], nv, peso)
        filas.append({"Escenario": nombre, "Nivel": nv, "Créditos esperados": p_.CREDITOS_ESPERADOS.sum(),
                      "Tasa global": p_.CREDITOS_ESPERADOS.sum() / total_cli})
    forma_tot = (perf.FORMA * perf.N_CLIENTES).sum()
    a, b = st.columns([1, 1.4], gap="medium")
    with a:
        st.markdown("### Créditos esperados por escenario")
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch",
                     column_config={"Nivel": st.column_config.NumberColumn(format="%.3f"),
                                    "Créditos esperados": st.column_config.NumberColumn(format="%.0f"),
                                    "Tasa global": st.column_config.NumberColumn(format="percent")})
        st.markdown("### ¿Y si la cartera crece?")
        crec = st.slider("Crecimiento de clientes (%)", -30, 100, 0, 5)
        st.metric("Créditos esperados con ese crecimiento", f"{total_cred * (1 + crec / 100):,.0f}",
                  f"{total_cred * crec / 100:+,.0f} vs. hoy", delta_color="off")
    with b:
        st.markdown("### Sensibilidad al nivel del mes")
        grid = np.round(np.arange(0.16, 0.33, 0.01), 3)
        sens = pd.DataFrame({"Nivel": grid, "Créditos esperados": grid * forma_tot})
        fig = px.area(sens, x="Nivel", y="Créditos esperados", color_discrete_sequence=[AMARILLO])
        fig.update_traces(line_width=2, fillcolor="rgba(234,179,8,0.18)")
        for nombre, nv in list(ESCENARIOS.items())[:3]:
            fig.add_vline(x=nv, line_dash="dot", line_color=GRIS)
        fig.add_vline(x=nivel, line_color=NARANJA, line_width=2,
                      annotation_text=f"activo {nivel:.3f} → {nivel * forma_tot:,.0f}",
                      annotation_position="top left", annotation_font_color=NARANJA)
        st.plotly_chart(estilo(fig, 470), width="stretch")
        nota(f"Cada +0.01 de nivel ≈ {forma_tot * 0.01:,.0f} créditos más. Líneas grises: escenarios predefinidos.")
 
# =====================================================================
# 4. Validación
# =====================================================================
elif seccion == SECCIONES[3]:
    st.markdown("## ¿Qué tan bien funciona? Validación histórica vs. línea base")
    modo = st.radio("Nivel del mes", ["estimado", "real"], horizontal=True, label_visibility="collapsed",
                    format_func=lambda x: {"real": "Nivel conocido (mide solo el reparto entre perfiles)",
                                           "estimado": "Nivel estimado con los otros meses (uso real)"}[x])
    vr = T["val_res"]
    vr = vr[(vr.NIVEL == modo) & (vr.METODO != "AUC cliente (HGB)")].copy()
    vr["Mes"] = vr.MES.map(mes_es)
    piv = vr.pivot(index="METODO", columns="Mes", values="MAE")
    base_mae = piv.loc["Línea base (misma tasa para todos)"]
    mod_mae = piv.loc["Modelo JAHMStat (mezcla)"]
    sin_jul = [c for c in piv.columns if not c.startswith("jul")]
    otro = "real" if modo == "estimado" else "estimado"
    vo = T["val_res"].query("NIVEL == @otro").groupby("METODO").MAE.mean()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("MAE modelo (4 meses)", f"{mod_mae.mean():.4f}",
              help=f"Sin julio: {mod_mae[sin_jul].mean():.4f}. Menor es mejor.")
    k2.metric("MAE línea base", f"{base_mae.mean():.4f}", help="Misma tasa para todos los perfiles.")
    k3.metric("Reducción del error", f"{1 - mod_mae.mean() / base_mae.mean():.0%}",
              f"{1 - mod_mae[sin_jul].mean() / base_mae[sin_jul].mean():.0%} sin julio")
    k4.metric(f"MAE con nivel {otro}", f"{vo['Modelo JAHMStat (mezcla)']:.4f}",
              help=f"Línea base con nivel {otro}: {vo['Línea base (misma tasa para todos)']:.4f}. Menor es mejor.")
    nota(f"Prueba honesta: cada mes de may a ago 2025 se predice entrenando solo con los otros meses. "
         f"MAE = error absoluto medio sobre los 20 perfiles (métrica del reto); menor es mejor. "
         f"En Kaggle (octubre, privado) el envío logró <b>0.004528</b> (3.er lugar).")
 
    a, b = st.columns([1, 1], gap="medium")
    with a:
        fig = px.bar(vr.sort_values("MES"), x="Mes", y="MAE", color="METODO", barmode="group",
                     color_discrete_map=COLOR_METODO, category_orders={"METODO": list(COLOR_METODO)},
                     labels={"METODO": "", "Mes": ""}, title="Error por mes (menor es mejor)")
        fig.update_layout(bargap=0.25, bargroupgap=0.08)
        st.plotly_chart(estilo(fig, 450).update_layout(margin=dict(t=70)), width="stretch")
    with b:
        t1, t2, t3 = st.tabs(["¿Por qué sin julio?", "Curva de captura", "Real vs. estimado"])
        with t1:
            # Prueba hecha con el mismo HGB e hiperparámetros, dejando fuera cada mes normal
            jul = pd.DataFrame({
                "Mes": ["may 2025", "jun 2025", "ago 2025"],
                "Error forma con julio": [0.0265, 0.0632, 0.0300],
                "Error forma sin julio": [0.0263, 0.0541, 0.0292],
                "Nivel con julio": [0.234, 0.241, 0.246],
                "Nivel sin julio": [0.201, 0.202, 0.198],
                "Nivel real": [0.197, 0.196, 0.209]})
            lj = jul.melt("Mes", ["Nivel con julio", "Nivel sin julio", "Nivel real"], var_name="Serie",
                          value_name="Nivel")
            fig = px.bar(lj, x="Mes", y="Nivel", color="Serie", barmode="group",
                         color_discrete_map={"Nivel con julio": NARANJA, "Nivel sin julio": AMARILLO, "Nivel real": GRIS},
                         labels={"Mes": ""})
            fig.update_yaxes(range=[0.15, 0.26])
            st.plotly_chart(estilo(fig, 250), width="stretch")
            st.dataframe(jul, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4f" if "forma" in c else "%.3f")
                                        for c in jul.columns if c != "Mes"})
            nota("Entrenar con julio infla el nivel predicho (~0.24 vs. real ~0.20) y empeora la forma en los "
                 "3 meses. Por eso el modelo se entrena sin julio y el nivel se maneja como escenario.")
        with t2:
            cap0 = pd.concat([pd.DataFrame({"PCT_CLIENTES": [0], "PCT_DESEMBOLSOS": [0]}), cap])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Al azar",
                                     line=dict(color=GRIS, width=2, dash="dot")))
            fig.add_trace(go.Scatter(x=cap0.PCT_CLIENTES, y=cap0.PCT_DESEMBOLSOS * 100, name="Modelo",
                                     line=dict(color=AMARILLO, width=3), fill="tonexty",
                                     fillcolor="rgba(234,179,8,0.15)"))
            fig.add_annotation(x=20, y=c20 * 100, text=f"top 20% → {c20:.0%}", showarrow=True,
                               arrowcolor=NARANJA, font=dict(color=NARANJA, size=14))
            fig.update_layout(xaxis_title="% de clientes contactados (de mayor a menor probabilidad)",
                              yaxis_title="% de desembolsos alcanzados")
            st.plotly_chart(estilo(fig, 400), width="stretch")
            auc = T["val_res"].query("METODO == 'AUC cliente (HGB)'").MAE.mean()
            nota(f"AUC promedio del modelo por cliente fuera de muestra: {auc:.3f}.")
        with t3:
            mes_sel = st.selectbox("Mes", sorted(T["val_perf"].MES.unique()), format_func=mes_es)
            vp = T["val_perf"]
            vp = vp[(vp.MES == mes_sel) & (vp.METODO != "Solo histórico por perfil")]
            fig = px.scatter(vp, x="TASA_REAL", y="TASA_PRED", color="METODO", hover_data=["ID_PERFIL"],
                             color_discrete_map=COLOR_METODO,
                             labels={"METODO": "", "TASA_REAL": "Tasa real", "TASA_PRED": "Tasa estimada",
                                     "ID_PERFIL": "Perfil"})
            lim = [0, vp[["TASA_REAL", "TASA_PRED"]].max().max() * 1.05]
            fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=GRIS, dash="dot", width=1),
                                     showlegend=False, hoverinfo="skip"))
            fig.update_traces(marker=dict(size=11, line=dict(width=2, color="white")), selector=dict(mode="markers"))
            fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            st.plotly_chart(estilo(fig, 340), width="stretch")
 
# =====================================================================
# 5. Explicaciones
# =====================================================================
elif seccion == SECCIONES[4]:
    NOMBRES = {"PROM_INC_RCC_ULT60M": "incrementos de deuda en el sistema (60m)",
               "MTOUSO_TARJETA_RCC": "uso de tarjeta de crédito",
               "NROENT_DIR_CONSUMO_RCC_3M": "nº de entidades con deuda de consumo",
               "SALCAP_TOT_RCC": "saldo de capital total en el sistema",
               "INGRESO": "ingreso", "NRO_DESEMBOLSOS_ENT_ULT60M": "desembolsos previos en la entidad",
               "RATIOSALDO_RCC_3M": "variación del saldo en 3 meses",
               "SALDO_CONVENIO_PROM_RCC_ULT12M": "saldo en convenios",
               "MESES_PENDIENTES_MAX": "meses pendientes por pagar", "AVANCE_MONTO_MAX": "avance del monto",
               "EDAD": "edad", "SOW_ENT": "participación de la entidad (SOW)",
               "AVANCE_CUO_TOT": "avance de cuotas"}
 
    def explicar(pid):
        fila = perf.set_index("ID_PERFIL").loc[pid]
        prom = perf.TASA_ESTIMADA.mean()
        rel = fila.TASA_ESTIMADA / prom - 1
        txt = (f"**{pid}** agrupa a clientes con **{fila.TRAMO_AVANCE.lower()}** y **{fila.TRAMO_SOW}**. "
               f"Hay **{int(fila.N_CLIENTES):,}** clientes. Su tasa esperada es **{fila.TASA_ESTIMADA:.1%}**, "
               f"{'por encima' if rel > 0 else 'por debajo'} del promedio de perfiles en {abs(rel):.0%}; "
               f"se esperan **{fila.CREDITOS_ESPERADOS:,.0f}** desembolsos (ranking #{int(fila.PRIORIDAD)} de 20).")
        if "SOW =100" in fila.TRAMO_SOW:
            txt += (" Toda la deuda de estos clientes ya está con la entidad, por eso rara vez buscan otro "
                    "crédito: conviene una estrategia de fidelización más que de colocación.")
        r = T["rasgos"][T["rasgos"].ID_PERFIL == pid].dropna()
        r = r[(r.RATIO_VS_TOTAL - 1).abs() > 0.15].copy()
        if len(r):
            r["d"] = (r.RATIO_VS_TOTAL - 1).abs()
            partes = [f"{NOMBRES.get(v, v)} {'más alto' if q > 1 else 'más bajo'} ({q:.1f}× la mediana)"
                      for v, q in r.sort_values("d", ascending=False).head(3)[["VARIABLE", "RATIO_VS_TOTAL"]].values]
            txt += " Frente al total de la cartera tiene " + "; ".join(partes) + "."
        acc = ("Prioridad alta: incluir en la campaña de este mes." if fila.PRIORIDAD <= 6 else
               "Prioridad media: contactar a los clientes de mayor probabilidad del perfil." if fila.PRIORIDAD <= 14
               else "Prioridad baja: no invertir llamadas masivas; solo casos puntuales de alta probabilidad.")
        return txt, acc
 
    st.markdown("## Explicaciones automáticas")
    a, b = st.columns([1, 1], gap="medium")
    with a:
        pid = st.selectbox("Perfil", M.IDS, index=15)
        txt, acc = explicar(pid)
        st.markdown(txt)
        st.success(f"**Acción sugerida:** {acc}")
        with st.expander("✨ Resumen ejecutivo con IA generativa (opcional)"):
            st.write("Envía **solo la tabla agregada de los 20 perfiles** (sin datos de clientes) a Claude "
                     "para redactar un resumen para gerencia.")
            hay_clave = bool(os.environ.get("ANTHROPIC_API_KEY"))
            if not hay_clave:
                st.info("Desactivado en este equipo (no hay ANTHROPIC_API_KEY). Para activarlo: "
                        "`pip install anthropic` y definir esa variable antes de abrir la app.")
            if st.button("✨ Generar resumen", disabled=not hay_clave):
                try:
                    import anthropic
                    agregado = perf[["ID_PERFIL", "TRAMO_AVANCE", "TRAMO_SOW", "N_CLIENTES", "TASA_ESTIMADA",
                                     "CREDITOS_ESPERADOS", "PRIORIDAD"]].round(4).to_csv(index=False)
                    prompt = (f"Eres analista comercial de una caja municipal en Perú. Con esta tabla de 20 perfiles "
                              f"de clientes (tasa esperada de desembolso de crédito de consumo el próximo mes, "
                              f"escenario '{esc}', nivel {nivel:.3f}), escribe en español un resumen ejecutivo de "
                              f"máximo 150 palabras y 3 acciones concretas para el equipo comercial.\n\n{agregado}")
                    with st.spinner("Redactando..."):
                        resp = anthropic.Anthropic().messages.create(
                            model="claude-opus-5-5", max_tokens=2000, output_config={"effort": "low"},
                            messages=[{"role": "user", "content": prompt}])
                    if resp.stop_reason == "refusal":
                        st.warning("El modelo no generó el resumen. Intenta de nuevo.")
                    else:
                        st.markdown("".join(x.text for x in resp.content if x.type == "text"))
                except Exception as e:  # la demo no debe caerse si no hay internet
                    st.error(f"No se pudo generar el resumen: {e}")
    with b:
        st.markdown("### ¿Qué variables usa más el modelo?")
        imp = T["importancia"].head(10).iloc[::-1].copy()
        imp["Variable"] = imp.VARIABLE.map(lambda v: NOMBRES.get(v, v))
        fig = px.bar(imp, x="IMPORTANCIA", y="Variable", orientation="h", color="IMPORTANCIA",
                     color_continuous_scale=[[0, "#fef3c7"], [1, "#a16207"]],
                     labels={"IMPORTANCIA": "Caída del AUC al desordenar la variable", "Variable": ""})
        estilo(fig, 470).update_coloraxes(showscale=False)
        st.plotly_chart(fig, width="stretch")
        nota("Importancia por permutación, medida fuera de muestra (agosto 2025).")
 
# =====================================================================
# 6. Actualizar datos y escalar
# =====================================================================
elif seccion == SECCIONES[5]:
    st.markdown("## Actualización mensual y escalabilidad")
    a, b = st.columns([1, 1.2], gap="medium")
    with a:
        st.markdown("### Cargar un nuevo corte")
        nota("Mismas columnas que <code>prueba.csv</code>. Se recalculan tasas, créditos esperados y la lista "
             "de contacto con el modelo vigente, en segundos.")
        archivo = st.file_uploader("Nuevo corte mensual (CSV)", type=["csv"])
        c1, c2 = st.columns(2)
        if archivo is not None and c1.button("Procesar corte", type="primary", width="stretch"):
            try:
                nuevo = pd.read_csv(io.BytesIO(archivo.getvalue()))
                faltan = [c for c in art["feats"] if c not in nuevo.columns]
                if faltan:
                    st.error(f"Faltan columnas: {', '.join(faltan[:8])}{'...' if len(faltan) > 8 else ''}")
                else:
                    if "ID_REGISTRO" not in nuevo.columns:
                        nuevo["ID_REGISTRO"] = [f"C{i:07d}" for i in range(len(nuevo))]
                    p_new, c_new = M.puntuar_corte(nuevo, art["modelo"], art["feats"], art["categorias"],
                                                   art["forma_h"], M.NIVEL_OCTUBRE)
                    cols = [c for c in T["clientes"].columns if c in c_new.columns]
                    st.session_state.corte = {"nombre": f"{archivo.name} ({len(nuevo):,} clientes)",
                                              "perfiles": p_new, "clientes": c_new[cols]}
                    st.rerun()
            except Exception as e:
                st.error(f"No se pudo procesar el archivo: {e}")
        if c2.button("Volver al corte original", width="stretch"):
            del st.session_state["corte"]
            st.rerun()
        st.markdown(f"<span class='chip'>En uso: {corte['nombre']}</span>", unsafe_allow_html=True)
        st.markdown("### Revisión de sesgos")
        s = T["sesgos"].groupby(["VARIABLE", "GRUPO"]).agg(N=("N", "sum"), TASA_REAL=("TASA_REAL", "mean"),
                                                           TASA_PRED=("TASA_PRED", "mean")).reset_index()
        s["DIFERENCIA_PP"] = (s.TASA_PRED - s.TASA_REAL) * 100
        st.dataframe(s, hide_index=True, width="stretch",
                     column_config={"VARIABLE": "Variable", "GRUPO": "Grupo",
                                    "TASA_REAL": st.column_config.NumberColumn("Tasa real", format="percent"),
                                    "TASA_PRED": st.column_config.NumberColumn("Tasa predicha", format="percent"),
                                    "DIFERENCIA_PP": st.column_config.NumberColumn("Dif. (pp)", format="%.2f")})
        nota("Diferencias menores a 1 pp por género y edad (fuera de muestra).")
    with b:
        st.markdown("### Cómo escala")
        st.markdown(f"""
- **Reentrenamiento mensual:** al cerrar el mes se agrega el mes con su TARGET a `entrenamiento.csv` y se corre
  `python preparar.py ..` (**1 a 2 min** en una laptop, con {len(art['meses_entrenamiento'])} meses y ~270 mil filas).
  Se regeneran el modelo, la forma histórica y la validación.
- **Volumen:** puntuar 68 mil clientes toma ~1 s; el modelo (HistGradientBoosting) escala a millones de filas.
- **Integración con el banco:** `motor.puntuar_corte()` es una función pura: un job programado puede leer el corte
  del data warehouse y escribir tasas y listas en una tabla para el CRM.
- **Privacidad:** todo corre local; la lista usa el ID anonimizado. La IA generativa solo recibe datos agregados.
- **Sesgos:** se monitorea tasa real vs. predicha por género y edad cada mes; se pueden quitar esas variables si
  la política del banco lo exige.
- **Uso declarado de IA:** el código del tablero se armó con apoyo de un asistente de IA (Claude) y fue revisado
  por el equipo; el resumen ejecutivo opcional usa Claude.
""")
 