# -*- coding: utf-8 -*-

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import streamlit as st
import pandas as pd

from core.model import ModelConfig, PCModel
from core.plots import plot_monitor, plot_utilization, plot_wait_hist


st.set_page_config(page_title="Базовая модель", page_icon="🖥️", layout="wide")

st.title("Базовая модель")

with st.sidebar:
    st.header("Параметры модели")

    # Последняя сохранённая конфигурация (переживает переходы между страницами)
    SAVED = st.session_state.get("stress_cfg", {})

    sim_time = st.slider("Время моделирования", 100.0, 1000.0,
                         float(SAVED.get("sim_time", 300.0)), 50.0)
    lambda_sys = st.number_input("λ_сист", 0.0, 10.0,
                                 float(SAVED.get("lambda_sys", 0.8)), 0.1)
    lambda_user = st.number_input("λ_польз", 0.0, 10.0,
                                  float(SAVED.get("lambda_user", 0.7)), 0.1)
    queue_cap = st.number_input("L, ёмкость ready queue", 1, 1000,
                                int(SAVED.get("ready_queue_capacity", 100)), 5)
    tdr_timeout = st.number_input("T_wd, таймаут TDR", 0.0, 100.0,
                                  float(SAVED.get("tdr_timeout", 10.0)), 0.5)
    dispatchers = st.selectbox(
        "N_plan, потоки планирования", (1, 2, 4, 8),
        index=(1, 2, 4, 8).index(int(SAVED.get("dispatcher_threads", 4))))
    policy = st.selectbox(
        "Дисциплина ready queue", ("PRIORITY", "FIFO"),
        index=0 if SAVED.get("policy", "PRIORITY") == "PRIORITY" else 1)
    seed = st.number_input("Seed", 0, 100000, int(SAVED.get("seed", 42)), 1)

    with st.expander("Допущения модели"):
        hang_prob = st.slider("Вероятность зависания потока", 0.0, 0.2,
                              float(SAVED.get("hang_probability", 0.02)), 0.005)
        num_p = st.number_input("Число P-cores", 1, 32,
                                int(SAVED.get("num_p_cores", 4)), 1)
        num_e = st.number_input("Число E-cores", 1, 64,
                                int(SAVED.get("num_e_cores", 8)), 1)
        gpu_queues = st.number_input("Аппаратные очереди GPU", 1, 8,
                                     int(SAVED.get("gpu_queues", 2)), 1)
        ram_mb = st.number_input("Объём ОЗУ, МБ", 1024.0, 65536.0,
                                 float(SAVED.get("total_ram_mb", 16384.0)), 1024.0)
        quantum = st.number_input("Квант времени CPU", 0.005, 1.0,
                                  float(SAVED.get("cpu_quantum", 0.05)), 0.005)
        ctx = st.number_input("Переключение контекста", 0.0, 0.1,
                              float(SAVED.get("context_switch", 0.002)), 0.001)
        gpu_reset = st.number_input("Время сброса GPU-драйвера", 0.0, 10.0,
                                    float(SAVED.get("gpu_reset_time", 1.5)), 0.5)
        t_net = st.number_input("Среднее время SmartNIC", 0.01, 10.0,
                                float(SAVED.get("t_net", 0.6)), 0.05)
        t_npu = st.number_input("Среднее время NPU", 0.01, 10.0,
                                float(SAVED.get("t_npu", 0.25)), 0.05)
        use_cache = st.checkbox("Модель кэша L1/L2",
                                value=bool(SAVED.get("use_cache_model", True)))

    run_button = st.button("Запустить модель")   # больше НЕ form_submit_button

# Синхронизация: текущие значения органов управления сохраняются
# при КАЖДОЙ перезагрузке страницы, кнопка для этого не нужна.
# sim_time и seed не сохраняем — у экспериментов они свои.
st.session_state["stress_cfg"] = {
    "lambda_sys": float(lambda_sys),
    "lambda_user": float(lambda_user),
    "ready_queue_capacity": int(queue_cap),
    "tdr_timeout": float(tdr_timeout),
    "dispatcher_threads": int(dispatchers),
    "policy": policy,
    "hang_probability": float(hang_prob),
    "num_p_cores": int(num_p),
    "num_e_cores": int(num_e),
    "gpu_queues": int(gpu_queues),
    "total_ram_mb": float(ram_mb),
    "cpu_quantum": float(quantum),
    "context_switch": float(ctx),
    "gpu_reset_time": float(gpu_reset),
    "t_net": float(t_net),
    "t_npu": float(t_npu),
    "use_cache_model": bool(use_cache),
}

if run_button:
    cfg = ModelConfig(
        sim_time=float(sim_time),
        lambda_sys=float(lambda_sys),
        lambda_user=float(lambda_user),
        ready_queue_capacity=int(queue_cap),
        tdr_timeout=float(tdr_timeout),
        dispatcher_threads=int(dispatchers),
        policy=policy,
        seed=int(seed),
        hang_probability=float(hang_prob),
        num_p_cores=int(num_p),
        num_e_cores=int(num_e),
        gpu_queues=int(gpu_queues),
        total_ram_mb=float(ram_mb),
        cpu_quantum=float(quantum),
        context_switch=float(ctx),
        gpu_reset_time=float(gpu_reset),
        t_net=float(t_net),
        t_npu=float(t_npu),
        use_cache_model=bool(use_cache),
    )
    with st.spinner("Выполняется моделирование..."):
        st.session_state["base_result"] = PCModel(cfg).run()

if "base_result" in st.session_state:
    result = st.session_state["base_result"]
    metrics = result["metrics"]

    st.subheader("Ключевые показатели")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Обслужено", metrics["served"])
    c2.metric("Отказы (queue + OOM)", metrics["rejected"])
    c3.metric("Завершено по зависанию", metrics["killed_hang"])
    c4.metric("Ложные срабатывания TDR", metrics["killed_tdr_false"])

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("W_sys", round(metrics["W_sys"], 3))
    c6.metric("W_user", round(metrics["W_user"], 3))
    c7.metric("K дискриминации", round(metrics["K_discrimination"], 3))
    c8.metric("N_act по Литтлу", round(metrics["N_act_little"], 3))

    c9, c10, c11, c12 = st.columns(4)
    c9.metric("OOM-завершения", metrics["oom_killed"])
    c10.metric("События TDR", metrics["tdr_events"])
    c11.metric("Потеряли контекст при TDR", metrics["tdr_collateral"])
    c12.metric("Вытеснений (preemption)", metrics["preemptions"])

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Динамика", "Загрузка исполнителей", "Время ожидания", "Журнал событий"]
    )

    with tab1:
        st.pyplot(plot_monitor(result["monitor"]))

    with tab2:
        st.pyplot(plot_utilization(metrics))
        util_df = pd.DataFrame(
            {
                "Исполнитель": ["P-cores", "E-cores", "GPU", "SmartNIC", "NPU"],
                "Загрузка": [
                    metrics["util_p"], metrics["util_e"], metrics["util_gpu"],
                    metrics["util_nic"], metrics["util_npu"],
                ],
            }
        )
        st.dataframe(util_df, hide_index=True)

    with tab3:
        st.pyplot(plot_wait_hist(result["waits"]))

    with tab4:
        st.write("Показаны первые 1000 событий.")
        # Приводим все колонки к строкам, чтобы PyArrow не падал
        # на смешанных типах (числа + прочерки)
        events_show = (
            result["events"]
            .head(1000)
            .astype(str)
            .replace("nan", "-")
        )
        st.dataframe(events_show, hide_index=True, width="stretch")

    with st.expander("Все метрики"):
        rows = []
        for k, v in metrics.items():
            rows.append(
                {"Показатель": k,
                 "Значение": f"{v:.4f}" if isinstance(v, float) else str(v)}
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)