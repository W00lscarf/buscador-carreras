import uuid
from dataclasses import dataclass
from datetime import datetime, date, time, timedelta

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Solicitud de vehículos (maqueta)", layout="wide")


# ============================================================
# MODELO DE DATOS FICTICIO
# ============================================================
@dataclass
class EstadoReserva:
    BORRADOR: str = "Borrador"
    PENDIENTE_JEFATURA: str = "Pendiente jefatura"
    RECHAZADA_JEFATURA: str = "Rechazada jefatura"
    APROBADA_JEFATURA: str = "Aprobada jefatura"
    RECHAZO_OPERATIVO: str = "Rechazo operativo"
    CONFLICTO: str = "Conflicto detectado"
    CONFIRMADA: str = "Confirmada"


EST = EstadoReserva()


def seed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    vehiculos = pd.DataFrame(
        [
            {"vehiculo_id": "VH-001", "modelo": "Toyota Hilux", "patente": "AA-BB-11", "estado": "Disponible"},
            {"vehiculo_id": "VH-002", "modelo": "Nissan NP300", "patente": "CC-DD-22", "estado": "Disponible"},
            {"vehiculo_id": "VH-003", "modelo": "Hyundai Staria", "patente": "EE-FF-33", "estado": "Mantenimiento"},
        ]
    )

    conductores = pd.DataFrame(
        [
            {"conductor_id": "CD-001", "nombre": "María Soto", "licencia": "A2", "estado": "Disponible"},
            {"conductor_id": "CD-002", "nombre": "Luis Rojas", "licencia": "A2", "estado": "Disponible"},
            {"conductor_id": "CD-003", "nombre": "Pedro Díaz", "licencia": "A2", "estado": "Permiso"},
        ]
    )

    base = datetime.now().replace(minute=0, second=0, microsecond=0) + timedelta(days=1)
    bloqueos = pd.DataFrame(
        [
            {
                "vehiculo_id": "VH-002",
                "inicio": base.replace(hour=9),
                "fin": base.replace(hour=13),
                "motivo": "Traslado gerencia",
            }
        ]
    )

    return vehiculos, conductores, bloqueos


def init_state():
    if "vehiculos" not in st.session_state:
        v, c, b = seed_data()
        st.session_state["vehiculos"] = v
        st.session_state["conductores"] = c
        st.session_state["bloqueos"] = b

    if "reservas" not in st.session_state:
        st.session_state["reservas"] = pd.DataFrame(
            columns=[
                "reserva_id",
                "solicitante",
                "fecha_inicio",
                "fecha_fin",
                "origen",
                "destino",
                "vehiculo_id",
                "conductor_id",
                "estado",
                "event_id",
                "creado_en",
            ]
        )

    if "historial" not in st.session_state:
        st.session_state["historial"] = pd.DataFrame(
            columns=["reserva_id", "etapa", "decision", "actor", "comentario", "fecha"]
        )


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def agregar_historial(reserva_id: str, etapa: str, decision: str, actor: str, comentario: str = ""):
    st.session_state["historial"] = pd.concat(
        [
            st.session_state["historial"],
            pd.DataFrame(
                [
                    {
                        "reserva_id": reserva_id,
                        "etapa": etapa,
                        "decision": decision,
                        "actor": actor,
                        "comentario": comentario,
                        "fecha": now_str(),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )


def hay_solape(inicio_a: datetime, fin_a: datetime, inicio_b: datetime, fin_b: datetime) -> bool:
    return inicio_a < fin_b and fin_a > inicio_b


def vehiculo_disponible(vehiculo_id: str, inicio: datetime, fin: datetime, excluir_reserva_id: str | None = None) -> bool:
    bloqueos = st.session_state["bloqueos"]
    reservas = st.session_state["reservas"]

    for _, b in bloqueos[bloqueos["vehiculo_id"] == vehiculo_id].iterrows():
        if hay_solape(inicio, fin, b["inicio"], b["fin"]):
            return False

    activas = reservas[reservas["estado"].isin([EST.PENDIENTE_JEFATURA, EST.APROBADA_JEFATURA, EST.CONFIRMADA])]
    if excluir_reserva_id:
        activas = activas[activas["reserva_id"] != excluir_reserva_id]

    for _, r in activas[activas["vehiculo_id"] == vehiculo_id].iterrows():
        if hay_solape(inicio, fin, r["fecha_inicio"], r["fecha_fin"]):
            return False

    return True


def opciones_disponibles(inicio: datetime, fin: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    vehiculos = st.session_state["vehiculos"]
    conductores = st.session_state["conductores"]

    vehiculos_ok = vehiculos[vehiculos["estado"] == "Disponible"].copy()
    vehiculos_ok = vehiculos_ok[
        vehiculos_ok["vehiculo_id"].apply(lambda vid: vehiculo_disponible(vid, inicio, fin))
    ]

    # Para maqueta: conductor disponible por estado simple.
    conductores_ok = conductores[conductores["estado"] == "Disponible"].copy()

    return vehiculos_ok, conductores_ok


# ============================================================
# UI
# ============================================================
init_state()

st.title("🚐 Solicitud de vehículos · Maqueta en Streamlit")
st.caption(
    "Primera versión en Streamlit basada en tu flujo: consulta, aprobación de jefatura, validación de flota, "
    "detección de conflicto y confirmación con EventID ficticio."
)

with st.sidebar:
    st.subheader("Acciones rápidas")
    if st.button("Reiniciar datos de demo"):
        for key in ["vehiculos", "conductores", "bloqueos", "reservas", "historial"]:
            st.session_state.pop(key, None)
        init_state()
        st.success("Datos reiniciados.")

    st.markdown("---")
    reservas = st.session_state["reservas"]
    st.metric("Reservas totales", len(reservas))
    st.metric("Pendientes jefatura", int((reservas["estado"] == EST.PENDIENTE_JEFATURA).sum()) if not reservas.empty else 0)
    st.metric("Aprobadas jefatura", int((reservas["estado"] == EST.APROBADA_JEFATURA).sum()) if not reservas.empty else 0)
    st.metric("Confirmadas", int((reservas["estado"] == EST.CONFIRMADA).sum()) if not reservas.empty else 0)


tab_solicitud, tab_jefatura, tab_flota, tab_datos = st.tabs(
    ["1) Solicitud", "2) Jefatura", "3) Flota", "4) Datos ficticios"]
)

with tab_solicitud:
    st.subheader("Usuario completa solicitud")

    with st.form("crear_solicitud"):
        c1, c2 = st.columns(2)
        solicitante = c1.text_input("Solicitante", value="Ana Pérez")
        fecha_viaje = c2.date_input("Fecha", value=date.today() + timedelta(days=1))

        c3, c4 = st.columns(2)
        hora_inicio = c3.time_input("Hora inicio", value=time(9, 0))
        hora_fin = c4.time_input("Hora fin", value=time(11, 0))

        c5, c6 = st.columns(2)
        origen = c5.text_input("Origen", value="Casa Matriz")
        destino = c6.text_input("Destino", value="Sucursal Centro")

        submitted = st.form_submit_button("Consultar disponibilidad y guardar")

    if submitted:
        inicio = datetime.combine(fecha_viaje, hora_inicio)
        fin = datetime.combine(fecha_viaje, hora_fin)

        if fin <= inicio:
            st.error("La hora de fin debe ser posterior a la hora de inicio.")
        else:
            veh_ok, con_ok = opciones_disponibles(inicio, fin)
            if veh_ok.empty or con_ok.empty:
                st.error("No disponible: no hay combinación de vehículo + conductor para ese bloque horario.")
            else:
                vehiculo_id = veh_ok.iloc[0]["vehiculo_id"]
                conductor_id = con_ok.iloc[0]["conductor_id"]

                reserva_id = f"RSV-{uuid.uuid4().hex[:8].upper()}"
                nueva = pd.DataFrame(
                    [
                        {
                            "reserva_id": reserva_id,
                            "solicitante": solicitante,
                            "fecha_inicio": inicio,
                            "fecha_fin": fin,
                            "origen": origen,
                            "destino": destino,
                            "vehiculo_id": vehiculo_id,
                            "conductor_id": conductor_id,
                            "estado": EST.PENDIENTE_JEFATURA,
                            "event_id": "",
                            "creado_en": now_str(),
                        }
                    ]
                )
                st.session_state["reservas"] = pd.concat([st.session_state["reservas"], nueva], ignore_index=True)
                agregar_historial(reserva_id, "Solicitud", "Creada", solicitante, "Se guarda en ReservasVehiculos")

                st.success(
                    f"Solicitud {reserva_id} creada. Se asignó {vehiculo_id}/{conductor_id} y quedó {EST.PENDIENTE_JEFATURA}."
                )

    st.markdown("#### ReservasVehiculos")
    st.dataframe(st.session_state["reservas"], use_container_width=True)

with tab_jefatura:
    st.subheader("Power Automate envía aprobación a jefatura")
    pendientes = st.session_state["reservas"]
    pendientes = pendientes[pendientes["estado"] == EST.PENDIENTE_JEFATURA]

    if pendientes.empty:
        st.info("No hay solicitudes pendientes de jefatura.")
    else:
        reserva_id = st.selectbox("Solicitud", pendientes["reserva_id"].tolist(), key="sel_jefatura")
        decision = st.radio("¿Jefatura aprueba?", ["Sí", "No"], horizontal=True)
        comentario = st.text_input("Comentario", key="comentario_jef")

        if st.button("Procesar jefatura"):
            idx = st.session_state["reservas"].index[st.session_state["reservas"]["reserva_id"] == reserva_id][0]
            if decision == "Sí":
                st.session_state["reservas"].at[idx, "estado"] = EST.APROBADA_JEFATURA
                agregar_historial(reserva_id, "Jefatura", "Aprobada", "Jefatura", comentario)
                st.success(f"{reserva_id} aprobada por jefatura.")
            else:
                st.session_state["reservas"].at[idx, "estado"] = EST.RECHAZADA_JEFATURA
                agregar_historial(reserva_id, "Jefatura", "Rechazada", "Jefatura", comentario)
                st.warning(f"{reserva_id} rechazada por jefatura. Usuario notificado (simulado).")

with tab_flota:
    st.subheader("Revisión encargado de flota")
    aprobadas = st.session_state["reservas"]
    aprobadas = aprobadas[aprobadas["estado"] == EST.APROBADA_JEFATURA]

    if aprobadas.empty:
        st.info("No hay reservas aprobadas por jefatura pendientes de revisión de flota.")
    else:
        reserva_id = st.selectbox("Solicitud aprobada", aprobadas["reserva_id"].tolist(), key="sel_flota")
        decision_flota = st.radio("¿Flota confirma?", ["Sí", "No"], horizontal=True, key="flota_decision")
        comentario_flota = st.text_input("Comentario flota", key="flota_comment")

        if st.button("Procesar flota"):
            idx = st.session_state["reservas"].index[st.session_state["reservas"]["reserva_id"] == reserva_id][0]
            reserva = st.session_state["reservas"].loc[idx]

            if decision_flota == "No":
                st.session_state["reservas"].at[idx, "estado"] = EST.RECHAZO_OPERATIVO
                agregar_historial(reserva_id, "Flota", "Rechazo operativo", "Flota", comentario_flota)
                st.error(f"{reserva_id} rechazada operativamente. Usuario notificado (simulado).")
            else:
                sigue_disponible = vehiculo_disponible(
                    reserva["vehiculo_id"], reserva["fecha_inicio"], reserva["fecha_fin"], excluir_reserva_id=reserva_id
                )
                if not sigue_disponible:
                    st.session_state["reservas"].at[idx, "estado"] = EST.CONFLICTO
                    agregar_historial(reserva_id, "Flota", "Conflicto detectado", "Flota", "Revalidación de disponibilidad fallida")
                    st.warning("Se detectó conflicto en revalidación de disponibilidad.")
                else:
                    event_id = f"evt_{uuid.uuid4().hex[:10]}"
                    st.session_state["reservas"].at[idx, "estado"] = EST.CONFIRMADA
                    st.session_state["reservas"].at[idx, "event_id"] = event_id
                    agregar_historial(reserva_id, "Flota", "Confirmada", "Flota", comentario_flota)
                    st.success(f"{reserva_id} confirmada. Evento de calendario ficticio: {event_id}.")

    st.markdown("#### HistorialAprobaciones")
    st.dataframe(st.session_state["historial"], use_container_width=True)

with tab_datos:
    st.subheader("Bases de datos ficticias (ejemplo)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Vehículos**")
        st.dataframe(st.session_state["vehiculos"], use_container_width=True)
        st.markdown("**BloqueosVehiculos**")
        st.dataframe(st.session_state["bloqueos"], use_container_width=True)
    with c2:
        st.markdown("**Conductores**")
        st.dataframe(st.session_state["conductores"], use_container_width=True)
        st.markdown("**ReservasVehiculos**")
        st.dataframe(st.session_state["reservas"], use_container_width=True)

st.caption("Prototipo demostrativo en Streamlit. Sin integración real con Power Apps, Power Automate u Outlook Calendar.")
