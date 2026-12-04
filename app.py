from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ETIQUETAS = {
    "Shipping Mode": "Modo de envío", "Market": "Mercado",
    "Order Region": "Región de destino", "Category Name": "Categoría del producto",
    "Order Item Quantity": "Cantidad de unidades", "Sales": "Importe de venta (unidad del dataset)",
    "Type": "Tipo de pago", "Customer Segment": "Segmento del cliente",
}

def predecir(artefacto, entrada):
    fila = dict.fromkeys(artefacto["columnas"], 0)
    for campo in artefacto["pistas"]:
        valor = entrada[campo]
        if campo in artefacto["numericas"]:
            fila[campo] = valor
        else:
            if valor not in artefacto["categorias"][campo]:
                raise ValueError(f"Categoría no admitida: {campo}")
            clave = f"{campo}_{valor}"
            if clave in fila:
                fila[clave] = 1
    X = pd.DataFrame([fila], columns=artefacto["columnas"])
    prob = float(artefacto["modelo"].predict_proba(X)[0, 1])
    return prob, prob > artefacto["umbral"]

@st.cache_resource
def cargar_modelo():
    # Solo cargar el artefacto de confianza exportado desde el Colab del equipo.
    return joblib.load(Path(__file__).with_name("modelo.joblib"))

def main():
    st.set_page_config(page_title="Alerta de retrasos", page_icon="📦")
    st.title("Alerta temprana de retrasos")
    st.write("Completa los datos del pedido para estimar si conviene darle seguimiento prioritario.")
    st.caption("Prototipo académico entrenado con datos internacionales de DataCo. "
               "El resultado apoya una decisión; no garantiza cuándo llegará un pedido real.")
    try:
        artefacto = cargar_modelo()
    except FileNotFoundError:
        st.info("Falta el archivo modelo.joblib exportado desde Colab.")
        st.stop()
    with st.form("pedido"):
        entrada = {}
        for campo in artefacto["pistas"]:
            etiqueta = ETIQUETAS.get(campo, campo)
            if campo == "Order Item Quantity":
                entrada[campo] = st.number_input(etiqueta, min_value=1, max_value=5, value=1, step=1)
            elif campo == "Sales":
                entrada[campo] = st.number_input(etiqueta, min_value=0.0, value=100.0, format="%.6f")
            elif campo in artefacto["numericas"]:
                entrada[campo] = st.number_input(etiqueta, value=0.0)
            else:
                entrada[campo] = st.selectbox(etiqueta, artefacto["categorias"][campo])
        enviar = st.form_submit_button("Estimar riesgo")
    if enviar:
        prob, alerta = predecir(artefacto, entrada)
        st.metric("Riesgo estimado por el modelo", f"{prob:.2%}")
        if alerta:
            st.warning("Alerta: revisa el pedido antes de prometer una fecha.")
        else:
            st.success("Sin alerta para este pedido. Mantén el seguimiento habitual.")
        st.caption(f"Umbral usado en Colab: más de {artefacto['umbral']:.2%}.")

if __name__ == "__main__":
    main()
