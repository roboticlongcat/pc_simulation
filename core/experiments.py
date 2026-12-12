# -*- coding: utf-8 -*-
"""Расчётные эксперименты модели."""

from typing import Sequence

import pandas as pd

from .model import ModelConfig, PCModel


def _run_metrics(cfg: ModelConfig) -> dict:
    return PCModel(cfg).run()["metrics"]


def experiment_policy(
    reps: int = 3,
    sim_time: float = 300.0,
    seed_base: int = 1000,
    **overrides,
) -> pd.DataFrame:
    """Эксперимент 1: сравнение FIFO и приоритетной очереди."""
    rows = []
    for policy in ["FIFO", "PRIORITY"]:
        for rep in range(int(reps)):
            cfg = ModelConfig(policy=policy, sim_time=float(sim_time),
                              seed=seed_base + rep)
            for key, value in overrides.items():
                setattr(cfg, key, value)
            rows.append(_run_metrics(cfg))
    return pd.DataFrame(rows)


def experiment_dispatcher_threads(
    thread_counts: Sequence[int] = (1, 2, 4, 8),
    reps: int = 3,
    sim_time: float = 300.0,
    seed_base: int = 2000,
    **overrides,
) -> pd.DataFrame:
    """Эксперимент 2: исследование числа потоков планирования N_plan."""
    rows = []
    for threads in thread_counts:
        for rep in range(int(reps)):
            cfg = ModelConfig(dispatcher_threads=int(threads),
                              sim_time=float(sim_time),
                              seed=seed_base + int(threads) * 100 + rep)
            for key, value in overrides.items():
                setattr(cfg, key, value)
            rows.append(_run_metrics(cfg))
    return pd.DataFrame(rows)


def experiment_tdr(
    timeouts: Sequence[float] = (1.0, 2.0, 5.0, 10.0, 15.0, 20.0),
    reps: int = 3,
    sim_time: float = 300.0,
    policy: str = "PRIORITY",
    seed_base: int = 3000,
    **overrides,
) -> pd.DataFrame:
    """Эксперимент 3: исследование таймаута детектирования зависаний (TDR)."""
    rows = []
    for timeout in timeouts:
        for rep in range(int(reps)):
            cfg = ModelConfig(policy=policy, tdr_timeout=float(timeout),
                              sim_time=float(sim_time),
                              seed=seed_base + int(timeout * 100) + rep)
            for key, value in overrides.items():
                setattr(cfg, key, value)
            rows.append(_run_metrics(cfg))
    return pd.DataFrame(rows)