"""
AndesRetail - Segmentación de clientes (App 1)
  · Pestaña 1: exploración visual de los clústeres (Plotly, 2D/3D, ejes dinámicos)
  · Pestaña 2: clasificación de un cliente nuevo (st.form + modelo serializado)

Archivos requeridos (en la misma carpeta que app.py, o dentro de una subcarpeta "modelo"):
  preprocesador.joblib · kmeans_model.joblib · perfiles.json · andes_retail_segmentado.csv
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# 1. CONFIGURACIÓN
# ============================================================
st.set_page_config(page_title="AndesRetail - Segmentación", page_icon="📊", layout="wide")

ARCHIVOS = ["preprocesador.joblib", "kmeans_model.joblib", "perfiles.json", "andes_retail_segmentado.csv"]

VARIABLES_NUMERICAS = [
    "Recencia_Dias", "Frecuencia_Compras", "Gasto_Total_USD", "Ticket_Promedio_USD",
    "Antiguedad_Meses", "Articulos_Por_Orden", "Descuento_Promedio_Pct", "Puntaje_Satisfaccion",
]
HOVER = ["CustomerID", "Pais", "Canal_Principal", "Categoria_Favorita"]
PALETA = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]  # un color fijo por segmento (S1..S4)


# ============================================================
# 2. LOCALIZACIÓN Y CARGA DE ARTEFACTOS
# ============================================================
def ubicar_carpeta():
    """Busca la carpeta que contiene los 4 archivos del modelo (junto a app.py, en ./modelo o más abajo)."""
    aqui = Path(__file__).resolve().parent
    candidatas = [aqui, aqui / "modelo", Path.cwd(), Path.cwd() / "modelo"]
    candidatas += [p.parent for p in aqui.rglob("preprocesador.joblib")]
    for c in candidatas:
        if all((c / nombre).exists() for nombre in ARCHIVOS):
            return c
    return None


CARPETA = ubicar_carpeta()
if CARPETA is None:
    aqui = Path(__file__).resolve().parent
    st.error("No se encontraron los archivos del modelo. Deben estar en el repositorio junto a app.py, "
             "con estos nombres exactos: " + ", ".join(ARCHIVOS))
    st.write("Archivos que ve la app en su carpeta:",
             sorted(p.name for p in aqui.iterdir() if p.is_file()))
    st.stop()


@st.cache_resource
def cargar_modelo():
    preprocesador = joblib.load(CARPETA / "preprocesador.joblib")
    kmeans = joblib.load(CARPETA / "kmeans_model.joblib")
    with open(CARPETA / "perfiles.json", encoding="utf-8") as f:
        meta = json.load(f)
    return preprocesador, kmeans, meta


@st.cache_data
def cargar_base():
    return pd.read_csv(CARPETA / "andes_retail_segmentado.csv", index_col="CustomerID")


preprocesador, kmeans, meta = cargar_modelo()
base = cargar_base()

FEATURES = meta["features"]
ORDEN = meta["orden"]
COLORES = dict(zip(ORDEN, PALETA))


# ============================================================
# 3. FUNCIONES
# ============================================================
def clasificar_cliente(recencia: float, frecuencia: int, gasto: float):
    """Aplica el mismo preprocesamiento del entrenamiento (log1p + escalado) y predice el segmento.

    Devuelve (nombre_segmento, clúster, distancias_a_cada_centroide).
    """
    nuevo = pd.DataFrame([{"Recencia_Dias": recencia,
                           "Frecuencia_Compras": frecuencia,
                           "Gasto_Total_USD": gasto}])[FEATURES]
    X_esc = preprocesador.transform(nuevo)
    cluster = int(kmeans.predict(X_esc)[0])
    distancias = kmeans.transform(X_esc)[0]  # distancia euclidiana (espacio escalado) a cada centroide
    return meta["etiquetas"][str(cluster)], cluster, distancias


def grafico_dispersion(datos: pd.DataFrame, x: str, y: str, z: str, log_y: bool):
    """Dispersión 2D (o 3D si se elige eje Z) coloreada por segmento."""
    comunes = dict(color="Segmento", category_orders={"Segmento": ORDEN},
                   color_discrete_map=COLORES, hover_data=HOVER)
    if z == "Ninguno":
        fig = px.scatter(datos, x=x, y=y, log_y=log_y, opacity=0.65, **comunes)
    else:
        fig = px.scatter_3d(datos, x=x, y=y, z=z, opacity=0.75, **comunes)
    fig.update_layout(height=620, legend_title_text="Segmento")
    return fig


# ============================================================
# 4. INTERFAZ
# ============================================================
st.title("AndesRetail: segmentación de clientes con K-means")
st.caption(f"Modelo con k = {meta['k']} segmentos sobre {len(base):,} clientes. "
           f"Variables del modelo: {', '.join(FEATURES)} (transformación log1p + estandarización).")

tab_explorar, tab_clasificar = st.tabs(["Exploración de clústeres", "Clasificación de cliente nuevo"])

# ---------------------------------------------------------------- Pestaña 1
with tab_explorar:
    st.subheader("Exploración visual de los segmentos")

    col1, col2, col3, col4 = st.columns(4)
    eje_x = col1.selectbox("Eje X", VARIABLES_NUMERICAS, index=0)
    eje_y = col2.selectbox("Eje Y", VARIABLES_NUMERICAS, index=2)
    eje_z = col3.selectbox("Eje Z (3D, opcional)", ["Ninguno"] + VARIABLES_NUMERICAS, index=0)
    log_y = col4.checkbox("Escala logarítmica en Y (solo 2D)", value=True)

    seleccion = st.multiselect("Segmentos a mostrar", ORDEN, default=ORDEN)
    datos = base[base["Segmento"].isin(seleccion)].reset_index()

    if datos.empty:
        st.warning("Selecciona al menos un segmento.")
    else:
        st.plotly_chart(grafico_dispersion(datos, eje_x, eje_y, eje_z, log_y))

    st.markdown("**Perfil promedio por segmento**")
    perfil = base.groupby("Segmento")[VARIABLES_NUMERICAS].mean().reindex(ORDEN).round(1)
    perfil.insert(0, "Clientes", base["Segmento"].value_counts().reindex(ORDEN))
    st.dataframe(perfil)

# ---------------------------------------------------------------- Pestaña 2
with tab_clasificar:
    st.subheader("Clasificación de un cliente nuevo")
    st.caption("Ingrese las variables RFM del cliente. Se aplican el mismo logaritmo y escalador "
               "del entrenamiento, y el modelo K-means serializado asigna el segmento.")

    with st.form("form_cliente_nuevo"):
        c1, c2, c3 = st.columns(3)
        recencia = c1.number_input("Recencia (días desde la última compra)",
                                   min_value=0, max_value=1000, value=30, step=1)
        frecuencia = c2.number_input("Frecuencia (número de pedidos)",
                                     min_value=1, max_value=200, value=5, step=1)
        gasto = c3.number_input("Gasto total (USD)",
                                min_value=1.0, max_value=100000.0, value=500.0, step=10.0)
        enviado = st.form_submit_button("Clasificar cliente")

    if enviado:
        segmento, cluster, distancias = clasificar_cliente(recencia, frecuencia, gasto)
        info = meta["perfiles"][segmento]

        st.success(f"Segmento asignado: **{segmento}** (clúster {cluster})")

        izq, der = st.columns(2)
        izq.markdown("#### Descripción del perfil")
        izq.write(info["descripcion"])
        der.markdown("#### Oferta comercial recomendada")
        der.write(info["oferta"])

        # Comparación del cliente contra el promedio de su segmento
        promedio = base[base["Segmento"] == segmento][FEATURES].mean()
        comparacion = pd.DataFrame({
            "Cliente nuevo": [recencia, frecuencia, gasto],
            "Promedio del segmento": promedio.round(1).values,
        }, index=FEATURES)
        st.markdown("#### Cliente vs. promedio del segmento")
        st.dataframe(comparacion)

        # Distancia a cada centroide (menor = más cercano)
        dist = pd.Series({meta["etiquetas"][str(i)]: d for i, d in enumerate(distancias)})
        dist = dist.reindex(ORDEN).round(2).rename("Distancia al centroide (escala estandarizada)")
        st.markdown("#### Distancia a cada segmento")
        st.dataframe(dist)

        # Posición del cliente en el mapa de segmentos
        fig = px.scatter(base.reset_index(), x="Recencia_Dias", y="Gasto_Total_USD", color="Segmento",
                         category_orders={"Segmento": ORDEN}, color_discrete_map=COLORES,
                         opacity=0.35, log_y=True)
        fig.add_trace(go.Scatter(x=[recencia], y=[gasto], mode="markers", name="Cliente nuevo",
                                 marker=dict(symbol="star", size=20, color="black",
                                             line=dict(color="white", width=2))))
        fig.update_layout(height=450)
        st.plotly_chart(fig)
