import json
import re
import random
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import keras

st.set_page_config(page_title="HelpDesk AI", page_icon="🎫", layout="wide")

# ----------------------------------------------------------------------------
# Carga del modelo y del tokenizador
# ----------------------------------------------------------------------------
@st.cache_resource
def cargar_recursos():
    modelo = keras.models.load_model("modelo.keras")
    with open("tokenizador.json", encoding="utf-8") as f:
        config = json.load(f)
    indice = {palabra: i for i, palabra in enumerate(config["vocabulario"])}
    return modelo, config, indice


def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r"<[^>]+>", " ", texto)
    texto = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", texto)
    texto = re.sub(r"[^a-z0-9áéíóúüñ\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def a_secuencia(texto, indice, max_length):
    tokens = limpiar_texto(texto).split()[:max_length]
    ids = [indice.get(t, 1) for t in tokens]
    return ids + [0] * (max_length - len(ids))


# ----------------------------------------------------------------------------
# Reglas del servicio: tiempos de respuesta, acciones y respuesta sugerida
# ----------------------------------------------------------------------------
SLA = {"Alta": "2 horas", "Media": "8 horas", "Baja": "24 horas"}
COLOR = {"Alta": "#c53030", "Media": "#d69e2e", "Baja": "#38a169"}
ACCION = {
    "Alta": "Atender de inmediato y notificar al supervisor del área.",
    "Media": "Asignar a un agente del área durante la jornada.",
    "Baja": "Agregar a la cola normal del departamento.",
}

PALABRAS_URGENTES = ["urgente", "caído", "caida", "caída", "no funciona", "sin servicio", "inmediato",
                     "inmediata", "hackeo", "hackearon", "fraude", "robo", "pérdida de datos", "bloqueado"]

CUERPO = {
    "Soporte Técnico": (
        "Nuestro equipo de soporte técnico ya está revisando el problema que reporta. Para agilizar el "
        "diagnóstico, le agradecemos indicarnos el equipo o sistema afectado, desde cuándo ocurre la falla y, "
        "si es posible, una captura del mensaje de error."
    ),
    "Soporte de TI": (
        "El equipo de infraestructura de TI revisará el incidente en servidores, red o cuentas de acceso. "
        "Si el problema afecta a varios usuarios, lo trataremos como incidente general y le mantendremos "
        "informado de cada avance."
    ),
    "Soporte de Producto": (
        "Nuestro equipo de soporte de producto revisará el funcionamiento de su equipo o software. Le "
        "pedimos el modelo, el número de serie o la versión instalada para validar la garantía y darle "
        "la solución más rápida."
    ),
    "Facturación y Pagos": (
        "El área de facturación revisará los cargos de su cuenta. Si se confirma un cobro incorrecto o "
        "duplicado, el monto será reembolsado en un plazo de 3 a 5 días hábiles. Le agradecemos tener a mano "
        "el número de factura y la fecha del pago."
    ),
    "Devoluciones y Cambios": (
        "Hemos recibido su solicitud de devolución o cambio. Un asesor validará que el producto esté dentro "
        "del periodo de garantía y le enviará las instrucciones para el envío o la recolección."
    ),
    "Ventas y Preventa": (
        "Gracias por su interés en nuestros productos y servicios. Un asesor comercial se comunicará con "
        "usted para enviarle la cotización y resolver sus dudas sobre precios, disponibilidad y planes."
    ),
    "Interrupciones y Mantenimiento": (
        "Estamos al tanto de la interrupción del servicio y nuestros ingenieros ya trabajan para restablecerlo. "
        "Le notificaremos en cuanto el servicio vuelva a la normalidad."
    ),
    "Atención al Cliente": (
        "Un agente de atención al cliente revisará su solicitud y le dará seguimiento personalizado hasta "
        "resolverla."
    ),
    "Consultas Generales": (
        "Hemos recibido su consulta y un agente le responderá con la información solicitada."
    ),
    "Recursos Humanos": (
        "El área de Recursos Humanos revisará su solicitud y se pondrá en contacto con usted."
    ),
}
CUERPO_GENERICO = "Un agente del área asignada revisará su caso y le dará seguimiento."


def redactar_respuesta(cliente, ticket_id, departamento, prioridad):
    saludo = f"Estimado/a {cliente}:" if cliente else "Estimado/a cliente:"
    return (
        f"{saludo}\n\n"
        f"Gracias por comunicarse con nosotros. Hemos registrado su caso con el número {ticket_id}, "
        f"asignado al área de {departamento} con prioridad {prioridad.upper()}.\n\n"
        f"{CUERPO.get(departamento, CUERPO_GENERICO)}\n\n"
        f"Tiempo máximo de respuesta: {SLA[prioridad]}.\n\n"
        f"Atentamente,\nEquipo de {departamento}"
    )


# ----------------------------------------------------------------------------
# Interfaz
# ----------------------------------------------------------------------------
try:
    modelo, config, indice = cargar_recursos()
except Exception as e:
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

departamentos = config["departamentos"]
prioridades = config["prioridades"]
if "historial" not in st.session_state:
    st.session_state.historial = []
if "ticket" not in st.session_state:
    st.session_state.ticket = ""

with st.sidebar:
    st.header("ℹ️ Acerca del servicio")
    st.write(
        "HelpDesk AI lee el correo o la queja de un cliente, lo **enruta al departamento** correcto, "
        "le asigna una **prioridad** y redacta una **respuesta sugerida** lista para enviar."
    )
    st.metric("Accuracy — departamento", f"{config.get('accuracy_departamento', 0):.1%}")
    st.metric("Accuracy — prioridad", f"{config.get('accuracy_prioridad', 0):.1%}")
    st.caption(f"Modelo entrenado con {config.get('tickets_entrenamiento', 0)} tickets en español "
               "del Customer Support Ticket Dataset (Kaggle).")
    umbral = st.slider("Confianza mínima para enrutar automáticamente", 0.0, 1.0, 0.35, 0.05)
    st.divider()
    st.caption("Computación en la Nube — UTH\n\nMarlon Jared Saenz Blanco — 202230010131")

st.title("🎫 HelpDesk AI — Enrutador Inteligente de Tickets")
st.write(
    "Escriba o pegue el correo, la queja o el ticket del cliente. El sistema identifica el departamento "
    "responsable, la prioridad del caso y genera una respuesta sugerida."
)

EJEMPLOS = {
    "Cobro duplicado": "Buenas tardes, me cobraron dos veces la factura de este mes y necesito el reembolso del cargo duplicado.",
    "Servidor caído": "Urgente: el servidor principal está caído desde la mañana y nadie puede acceder al sistema ni a la red de la empresa.",
    "Equipo con falla": "Compré una laptop hace dos semanas y la pantalla parpadea constantemente, quiero saber si aplica la garantía.",
    "Cotización": "Hola, me interesa contratar sus servicios de consultoría en la nube para mi empresa, ¿me pueden enviar precios?",
}
st.write("**Ejemplos rápidos:**")
cols = st.columns(len(EJEMPLOS))
for col, (titulo, texto) in zip(cols, EJEMPLOS.items()):
    if col.button(titulo, use_container_width=True):
        st.session_state.ticket = texto

c1, c2 = st.columns([1, 1])
cliente = c1.text_input("Nombre del cliente (opcional)")
canal = c2.selectbox("Canal de entrada", ["Correo electrónico", "Chat", "Formulario web", "Llamada"])
st.text_area("Texto del ticket", key="ticket", height=130,
             placeholder="Ejemplo: No puedo iniciar sesión en mi cuenta desde ayer y necesito acceder hoy.")

if st.button("Clasificar y enrutar ticket", type="primary", use_container_width=True):
    texto = st.session_state.ticket.strip()
    if len(limpiar_texto(texto).split()) < 3:
        st.warning("Escriba un ticket con al menos tres palabras.")
    else:
        seq = np.array([a_secuencia(texto, indice, config["max_length"])], dtype="int32")
        prob_dep, prob_pri = modelo.predict(seq, verbose=0)
        prob_dep, prob_pri = prob_dep[0], prob_pri[0]
        orden = prob_dep.argsort()[::-1]
        departamento, confianza = departamentos[orden[0]], float(prob_dep[orden[0]])
        prioridad = prioridades[int(prob_pri.argmax())]

        # Escalamiento: si el texto contiene palabras críticas se eleva la prioridad
        escalado = prioridad != "Alta" and any(p in texto.lower() for p in PALABRAS_URGENTES)
        if escalado:
            prioridad = "Alta"

        revision = confianza < umbral
        ticket_id = f"TCK-{datetime.now():%y%m%d}-{random.randint(1000, 9999)}"

        st.divider()
        if revision:
            st.warning(
                f"⚠️ Confianza baja ({confianza:.0%}). El ticket pasa a **revisión manual**; "
                f"el modelo sugiere enviarlo a {departamento}."
            )
        else:
            st.success(f"✅ Ticket {ticket_id} enrutado automáticamente a **{departamento}**.")
        if prioridad == "Alta":
            st.error(f"🚨 Ticket de prioridad ALTA: {ACCION['Alta']}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Departamento", departamento, f"Confianza {confianza:.0%}", delta_color="off")
        m2.markdown(
            f"<div style='font-size:14px'>Prioridad</div>"
            f"<div style='background:{COLOR[prioridad]};color:white;border-radius:8px;"
            f"padding:6px 14px;font-size:24px;font-weight:600;display:inline-block'>{prioridad}</div>",
            unsafe_allow_html=True,
        )
        m3.metric("Tiempo máximo de respuesta", SLA[prioridad])
        m4.metric("Canal", canal)
        st.info(f"**Acción recomendada:** {ACCION[prioridad]}"
                + (" (prioridad elevada por palabras críticas en el texto)" if escalado else ""))

        izq, der = st.columns([1, 1])
        with izq:
            st.subheader("Respuesta sugerida")
            respuesta = redactar_respuesta(cliente.strip(), ticket_id, departamento, prioridad)
            st.text_area("Puede editarla antes de enviarla", respuesta, height=300)
            st.download_button("Descargar respuesta (.txt)", respuesta, file_name=f"{ticket_id}.txt")
        with der:
            st.subheader("Probabilidad por departamento")
            top = pd.DataFrame({
                "Departamento": [departamentos[i] for i in orden[:5]],
                "Probabilidad": [float(prob_dep[i]) for i in orden[:5]],
            })
            st.bar_chart(top.set_index("Departamento"), horizontal=True)
            st.subheader("Probabilidad por prioridad")
            st.bar_chart(pd.DataFrame({"Probabilidad": prob_pri}, index=prioridades))

        st.session_state.historial.append({
            "Ticket": ticket_id,
            "Hora": f"{datetime.now():%H:%M:%S}",
            "Canal": canal,
            "Cliente": cliente.strip() or "—",
            "Departamento": "Revisión manual" if revision else departamento,
            "Prioridad": prioridad,
            "Confianza": f"{confianza:.0%}",
        })

if st.session_state.historial:
    st.divider()
    st.subheader("📋 Bandeja de tickets procesados en esta sesión")
    hist = pd.DataFrame(st.session_state.historial)
    a, b = st.columns([2, 1])
    a.dataframe(hist, use_container_width=True, hide_index=True)
    b.write("**Tickets por departamento**")
    b.bar_chart(hist["Departamento"].value_counts())
    st.download_button("Descargar bandeja (.csv)", hist.to_csv(index=False).encode("utf-8"),
                       file_name="bandeja_tickets.csv", mime="text/csv")
