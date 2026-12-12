# -*- coding: utf-8 -*-
"""Графики результатов моделирования."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["font.family"] = "DejaVu Sans"


def _empty_fig(message: str = "Нет данных"):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    return fig


def _bar_series(series: pd.Series, ax, title: str, ylabel: str, color: str):
    values = series.to_numpy(dtype=float)
    labels = [str(i) for i in series.index]

    if np.allclose(values, 0.0):
        ax.text(
            0.5, 0.5,
            "Все значения равны 0\n(при таких параметрах событий нет)",
            ha="center", va="center", transform=ax.transAxes, fontsize=10,
        )
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1.0])
    else:
        bars = ax.bar(labels, values, color=color)
        top = max(float(np.nanmax(values)), 1e-9)
        ax.set_ylim(0, top * 1.15)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + top * 0.02,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)


def plot_monitor(monitor_df: pd.DataFrame):
    if monitor_df is None or monitor_df.empty:
        return _empty_fig("Нет данных мониторинга")

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(10, 7), sharex=True)

    axes[0].plot(monitor_df["time"], monitor_df["queue_len"],
                 label="Длина ready queue", linewidth=2)
    axes[0].plot(monitor_df["time"], monitor_df["active_raw"],
                 label="Активные потоки", linestyle="--")
    axes[0].plot(monitor_df["time"], monitor_df["active_capped"],
                 label="С ограничением по логическим процессорам", linestyle=":")
    axes[0].set_ylabel("Количество")
    axes[0].set_title("Динамика ready queue и активных потоков")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for col, label in [
        ("P_cores_busy", "P-cores"),
        ("E_cores_busy", "E-cores"),
        ("GPU_busy", "GPU"),
        ("NIC_busy", "SmartNIC"),
        ("NPU_busy", "NPU"),
    ]:
        axes[1].plot(monitor_df["time"], monitor_df[col], label=label, linewidth=1.5)
    axes[1].set_xlabel("Время")
    axes[1].set_ylabel("Занятых исполнителей")
    axes[1].set_title("Занятость исполнителей")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_utilization(metrics: dict):
    if not metrics:
        return _empty_fig("Нет метрик")

    keys = ["util_p", "util_e", "util_gpu", "util_nic", "util_npu"]
    labels = ["P-cores", "E-cores", "GPU", "SmartNIC", "NPU"]
    values = [metrics.get(k, 0.0) for k in keys]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values,
                  color=["#4C72B0", "#8172B3", "#DD8452", "#55A868", "#C44E52"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Коэффициент загрузки")
    ax.set_title("Загрузка исполнителей")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    return fig


def plot_wait_hist(waits_df: pd.DataFrame):
    if waits_df is None or waits_df.empty:
        return _empty_fig("Нет данных об ожидании")

    sys_w = waits_df.loc[waits_df["kind"] == "sys", "wait"]
    user_w = waits_df.loc[waits_df["kind"] == "user", "wait"]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist([sys_w, user_w], bins=30,
            label=["Системные", "Пользовательские"], alpha=0.7)
    ax.set_xlabel("Время ожидания в ready queue")
    ax.set_ylabel("Количество потоков")
    ax.set_title("Распределение времени ожидания")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_policy_summary(df: pd.DataFrame):
    if df is None or df.empty:
        return _empty_fig("Нет данных эксперимента")

    cols = ["policy", "W_sys", "W_user", "rejected",
            "killed_hang", "killed_tdr_false", "K_discrimination"]
    if not all(c in df.columns for c in cols):
        return _empty_fig("Недостаточно данных")

    summary = df.groupby("policy")[cols[1:]].mean()

    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(11, 7))

    waits = summary[["W_sys", "W_user"]]
    waits.plot(kind="bar", ax=axes[0, 0], color=["#4C72B0", "#DD8452"])
    axes[0, 0].set_title("Среднее время ожидания")
    axes[0, 0].set_ylabel("W")
    w_top = float(waits.to_numpy().max())
    axes[0, 0].set_ylim(0, w_top * 1.15 if w_top > 0 else 1.0)
    axes[0, 0].grid(True, axis="y", alpha=0.3)
    axes[0, 0].tick_params(axis="x", rotation=0)

    _bar_series(summary["rejected"], axes[0, 1],
                "Среднее число отказов", "rejected", "#C44E52")

    kills = summary[["killed_hang", "killed_tdr_false"]]
    k_top = float(kills.to_numpy().max())
    if k_top < 1e-12:
        axes[1, 0].text(0.5, 0.5, "Все значения равны 0", ha="center",
                        va="center", transform=axes[1, 0].transAxes, fontsize=10)
        axes[1, 0].set_ylim(0, 1)
    else:
        kills.plot(kind="bar", ax=axes[1, 0], color=["#55A868", "#8172B3"])
        axes[1, 0].set_ylim(0, k_top * 1.15)
    axes[1, 0].set_title("Завершения механизмом контроля зависаний")
    axes[1, 0].set_ylabel("Количество")
    axes[1, 0].grid(True, axis="y", alpha=0.3)
    axes[1, 0].tick_params(axis="x", rotation=0)

    _bar_series(summary["K_discrimination"], axes[1, 1],
                "Коэффициент дискриминации", "K_discrimination", "#CCB974")

    fig.tight_layout()
    return fig


def plot_dispatcher_summary(df: pd.DataFrame):
    if df is None or df.empty:
        return _empty_fig("Нет данных эксперимента")

    cols = ["dispatcher_threads", "W_avg", "rejected", "N_act_little",
            "util_cpu", "util_gpu", "util_nic", "util_npu"]
    if not all(c in df.columns for c in cols):
        return _empty_fig("Недостаточно данных")

    summary = df.groupby("dispatcher_threads")[cols[1:]].mean()

    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(11, 7))

    summary["W_avg"].plot(marker="o", ax=axes[0, 0], color="#4C72B0")
    axes[0, 0].set_title("Среднее время ожидания")
    axes[0, 0].grid(True, alpha=0.3)

    summary["rejected"].plot(marker="o", ax=axes[0, 1], color="#C44E52")
    axes[0, 1].set_title("Среднее число отказов")
    axes[0, 1].grid(True, alpha=0.3)

    summary[["util_cpu", "util_gpu", "util_nic", "util_npu"]].plot(
        marker="o", ax=axes[1, 0])
    axes[1, 0].set_title("Загрузка каналов")
    axes[1, 0].set_ylabel("Коэффициент загрузки")
    axes[1, 0].grid(True, alpha=0.3)

    summary["N_act_little"].plot(marker="o", ax=axes[1, 1], color="#55A868")
    axes[1, 1].set_title("Активные потоки по закону Литтла")
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_tdr_summary(df: pd.DataFrame):
    if df is None or df.empty:
        return _empty_fig("Нет данных эксперимента")

    cols = ["tdr_timeout", "served", "killed_hang", "killed_tdr_false",
            "false_completion_rate", "tdr_events"]
    if not all(c in df.columns for c in cols):
        return _empty_fig("Недостаточно данных")

    summary = df.groupby("tdr_timeout")[cols[1:]].mean()

    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(11, 7))

    summary[["served", "killed_hang", "killed_tdr_false"]].plot(
        marker="o", ax=axes[0, 0])
    axes[0, 0].set_title("Обслужено и завершено потоков")
    axes[0, 0].grid(True, alpha=0.3)

    summary["false_completion_rate"].plot(marker="o", ax=axes[0, 1], color="#C44E52")
    axes[0, 1].set_title("Доля ложных срабатываний TDR")
    axes[0, 1].grid(True, alpha=0.3)

    summary["tdr_events"].plot(marker="o", ax=axes[1, 0], color="#8172B3")
    axes[1, 0].set_title("Число событий TDR (сбросов драйвера GPU)")
    axes[1, 0].grid(True, alpha=0.3)

    summary["served"].plot(marker="o", ax=axes[1, 1], color="#55A868")
    axes[1, 1].set_title("Успешно обслуженные потоки")
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig