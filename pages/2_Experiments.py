# -*- coding: utf-8 -*-

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import streamlit as st
import pandas as pd

from core.experiments import (
    experiment_policy,
    experiment_dispatcher_threads,
    experiment_tdr,
)
from core.plots import (
    plot_policy_summary,
    plot_dispatcher_summary,
    plot_tdr_summary,
)


st.set_page_config(page_title="Эксперименты", page_icon="📊", layout="wide")

st.title("Расчётные эксперименты")

with st.sidebar:
    st.header("Параметры экспериментов")
    reps = st.slider("Число реплик", 2, 10, 3, 1)
    sim_time = st.slider("Время моделирования", 100.0, 1000.0, 300.0, 50.0)
    hang_prob = st.slider("Вероятность зависания (допущение)", 0.0, 0.2, 0.02, 0.005)
    st.divider()
    run_policy = st.button("Эксперимент 1: FIFO / PRIORITY", use_container_width=True)
    run_threads = st.button("Эксперимент 2: N_plan = 1, 2, 4, 8", use_container_width=True)
    run_tdr = st.button("Эксперимент 3: таймаут TDR", use_container_width=True)

use_base = st.sidebar.checkbox("Брать конфиг базовой модели", value=True)

base_cfg = st.session_state.get("stress_cfg", {}) if use_base else {}

def _ov(exclude: str) -> dict:
    """Наследуем конфиг базы, кроме фактора, который эксперимент варьирует сам."""
    ov = {k: v for k, v in base_cfg.items() if k != exclude}
    ov["hang_probability"] = float(hang_prob)   # слайдер экспериментов главнее
    return ov

with st.expander("Служебное: унаследованный конфиг"):
    st.json(base_cfg if base_cfg else {"пусто": "конфиг базовой модели не найден"})

if run_policy:
    with st.spinner("Эксперимент 1: FIFO / PRIORITY..."):
        st.session_state["df_policy"] = experiment_policy(
            reps=int(reps), sim_time=float(sim_time), **_ov("policy"))

if "df_policy" in st.session_state:
    st.subheader("Эксперимент 1. Сравнение FIFO и приоритетной очереди")
    df = st.session_state["df_policy"]
    st.pyplot(plot_policy_summary(df))
    st.dataframe(
        df[["policy", "served", "rejected", "P_refusal", "W_sys", "W_user",
            "K_discrimination", "killed_hang", "killed_tdr_false", "N_act_little"]]
        .groupby("policy").mean()
    )
    with st.expander("Сырые результаты"):
        st.dataframe(df)
    st.divider()

if run_threads:
    with st.spinner("Эксперимент 2: N_plan = 1, 2, 4, 8..."):
        st.session_state["df_threads"] = experiment_dispatcher_threads(
            thread_counts=(1, 2, 4, 8), reps=int(reps),
            sim_time=float(sim_time), **_ov("dispatcher_threads"))

if "df_threads" in st.session_state:
    st.subheader("Эксперимент 2. Число потоков планирования")
    df = st.session_state["df_threads"]
    st.pyplot(plot_dispatcher_summary(df))
    st.dataframe(
        df[["dispatcher_threads", "served", "rejected", "P_refusal", "W_avg",
            "N_act_direct", "N_act_little", "util_cpu", "util_gpu",
            "util_nic", "util_npu"]]
        .groupby("dispatcher_threads").mean()
    )
    with st.expander("Сырые результаты"):
        st.dataframe(df)
    st.divider()

if run_tdr:
    with st.spinner("Эксперимент 3: таймаут TDR..."):
        st.session_state["df_tdr"] = experiment_tdr(
            timeouts=(1.0, 2.0, 5.0, 10.0, 15.0, 20.0), reps=int(reps),
            sim_time=float(sim_time), **_ov("tdr_timeout"))

if "df_tdr" in st.session_state:
    st.subheader("Эксперимент 3. Таймаут детектирования зависаний (TDR)")
    df = st.session_state["df_tdr"]
    st.pyplot(plot_tdr_summary(df))
    st.dataframe(
        df[["tdr_timeout", "served", "killed_hang", "killed_tdr_false",
            "tdr_events", "tdr_collateral", "false_completion_rate", "W_avg"]]
        .groupby("tdr_timeout").mean()
    )
    with st.expander("Сырые результаты"):
        st.dataframe(df)