# -*- coding: utf-8 -*-
"""
Дискретно-событийная модель подсистемы запуска приложений на ПК.

Тема: «Моделирование и исследование механизмов приоритезации очередей
и контроля зависаний при запуске приложений на ПК».

Модель воспроизводит поведение современных ОС (Windows / Linux):
- ready queue (очередь готовых потоков) с дисциплиной FIFO или приоритетной;
- гибридный CPU: P-cores и E-cores как отдельные исполнители,
  распределение в стиле Intel Thread Director;
- квантование времени и вытеснение (preemption) на CPU;
- GPU с механизмом TDR (Timeout Detection and Recovery): при зависании
  перезапускается драйвер, соседние GPU-процессы теряют контекст;
- SmartNIC (сетевой ускоритель) и NPU (специализированный ускоритель);
- раздельный учёт ready queue и оперативной памяти с механизмом OOM;
- диспетчеры (потоки планирования), выполняющие переключение контекста.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import random
from collections import Counter

import pandas as pd
import simpy


# Базовый working set процесса в ОЗУ, МБ (зависит от профиля)
MEMORY_FOOTPRINT_MB = {
    "CPU": 256.0,
    "GPU": 1024.0,
    "NET": 64.0,
    "NPU": 512.0,
}


@dataclass
class ModelConfig:
    # ==========================================================
    # БАЗОВЫЕ ПАРАМЕТРЫ (таблица 1 задания)
    # ==========================================================
    lambda_sys: float = 0.8            # интенсивность системных процессов
    lambda_user: float = 0.7           # интенсивность пользовательских
    t_cpu_p: float = 0.5               # среднее время на P-ядре
    t_cpu_e: float = 0.8               # среднее время на E-ядре
    t_gpu: float = 1.2                 # среднее время на GPU
    ready_queue_capacity: int = 100    # L — ёмкость ready queue
    tdr_timeout: float = 10.0          # T_wd — таймаут детектирования зависаний
    dispatcher_threads: int = 4        # N_plan — число потоков планирования
    policy: str = "PRIORITY"           # FIFO | PRIORITY
    sim_time: float = 300.0
    seed: Optional[int] = 42

    # ==========================================================
    # АРХИТЕКТУРА ПОДСИСТЕМ (допущения, в задании не заданы числом)
    # ==========================================================
    num_p_cores: int = 4
    num_e_cores: int = 8
    gpu_queues: int = 2                # аппаратные очереди GPU
    t_net: float = 0.6                 # среднее время на SmartNIC
    t_npu: float = 0.25                # среднее время на NPU
    hang_probability: float = 0.02     # вероятность deadlock/hang потока
    cpu_quantum: float = 0.05          # квант времени планировщика
    context_switch: float = 0.002      # накладные расходы переключения контекста
    gpu_reset_time: float = 1.5        # время перезапуска GPU-драйвера при TDR
    total_ram_mb: float = 16384.0      # объём оперативной памяти
    use_cache_model: bool = True
    cache_l1_prob: float = 0.60
    cache_l2_prob: float = 0.30
    cache_l1_factor: float = 0.85
    cache_l2_factor: float = 1.00
    cache_miss_factor: float = 1.25
    profile_probs_sys: Dict[str, float] = field(
        default_factory=lambda: {"CPU": 0.70, "GPU": 0.10, "NET": 0.15, "NPU": 0.05}
    )
    profile_probs_user: Dict[str, float] = field(
        default_factory=lambda: {"CPU": 0.40, "GPU": 0.45, "NET": 0.10, "NPU": 0.05}
    )
    monitor_dt: float = 0.1

    @property
    def logical_processors(self) -> int:
        return self.num_p_cores + self.num_e_cores


@dataclass
class Proc:
    pid: int
    kind: str                 # sys / user
    pclass: int               # 0 — высокий приоритет, 1 — обычный
    profile: str              # CPU / GPU / NET / NPU
    created: float
    service: float
    hang: bool
    weight: float
    memory_mb: float
    remaining: float = 0.0
    hang_at: float = float("inf")
    core_pool: str = "E"      # P | E
    wait_end: Optional[float] = None
    end: Optional[float] = None
    outcome: str = "in_system"
    retries: int = 0
    tdr_interrupted: bool = False  # получил ли процесс interrupt от текущего TDR
    handle: object = None

    def __hash__(self):
        # Процесс должен быть хешируемым, чтобы храниться в множестве gpu_active
        return hash(self.pid)


class PCModel:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.env = simpy.Environment()

        if cfg.seed is not None:
            random.seed(cfg.seed)

        # Ready queue — очередь готовых потоков в ядре ОС
        self.ready_queue: List[Proc] = []

        # Оперативная память (working set процессов)
        self.ram_used_mb = 0.0

        # Исполнители: каждое ядро — отдельный ресурс с приоритетами
        self.p_cores = [
            simpy.PriorityResource(self.env, capacity=1)
            for _ in range(cfg.num_p_cores)
        ]
        self.e_cores = [
            simpy.PriorityResource(self.env, capacity=1)
            for _ in range(cfg.num_e_cores)
        ]
        self.gpu = simpy.PriorityResource(self.env, capacity=cfg.gpu_queues)
        self.nic = simpy.PriorityResource(self.env, capacity=1)
        self.npu = simpy.PriorityResource(self.env, capacity=1)

        self.gpu_active = set()

        self.pid = 0
        self.counters = Counter()

        self.wait_records: List[dict] = []
        self.wait_sys: List[float] = []
        self.wait_user: List[float] = []
        self.system_time_departed: List[float] = []

        self.busy_p = 0.0
        self.busy_e = 0.0
        self.busy_gpu = 0.0
        self.busy_nic = 0.0
        self.busy_npu = 0.0

        self.monitor_time: List[float] = []
        self.queue_samples: List[int] = []
        self.active_raw: List[int] = []
        self.active_capped: List[int] = []
        self.occ_samples: Dict[str, List[int]] = {
            "P_cores_busy": [],
            "E_cores_busy": [],
            "GPU_busy": [],
            "NIC_busy": [],
            "NPU_busy": [],
        }

        self.events: List[dict] = []

    # ----------------------------------------------------------
    # Служебные функции
    # ----------------------------------------------------------

    def _log(self, event: str, proc: Optional[Proc] = None, **extra):
        row = {"time": round(self.env.now, 3), "event": event}
        if proc is not None:
            row.update(
                {
                    "pid": proc.pid,
                    "kind": proc.kind,
                    "profile": proc.profile,
                    "hang": proc.hang,
                    "memory_mb": proc.memory_mb,
                }
            )
        row.update(extra)
        self.events.append(row)

    def _choose_profile(self, kind: str) -> str:
        probs = (
            self.cfg.profile_probs_sys if kind == "sys"
            else self.cfg.profile_probs_user
        )
        names = list(probs.keys())
        weights = list(probs.values())
        return random.choices(names, weights=weights, k=1)[0]

    def _sample_service_time(self, profile: str) -> float:
        cfg = self.cfg

        if profile == "CPU":
            mean = cfg.t_cpu_p if random.random() < 0.5 else cfg.t_cpu_e
            if cfg.use_cache_model:
                r = random.random()
                if r < cfg.cache_l1_prob:
                    mean *= cfg.cache_l1_factor
                elif r < cfg.cache_l1_prob + cfg.cache_l2_prob:
                    mean *= cfg.cache_l2_factor
                else:
                    mean *= cfg.cache_miss_factor
        elif profile == "GPU":
            mean = cfg.t_gpu
        elif profile == "NET":
            mean = cfg.t_net
        else:
            mean = cfg.t_npu

        mean = max(float(mean), 1e-6)
        return max(random.expovariate(1.0 / mean), 1e-6)

    def _select_index_from_queue(self) -> int:
        """FIFO или приоритетная дисциплина ready queue."""
        if self.cfg.policy.upper() != "PRIORITY":
            return 0
        return min(
            range(len(self.ready_queue)),
            key=lambda i: (
                self.ready_queue[i].pclass,
                -self.ready_queue[i].weight,
                self.ready_queue[i].created,
            ),
        )

    def _pick_core(self, proc: Proc):
        """
        Распределение в стиле Intel Thread Director:
        системные (приоритетные) потоки — на P-cores,
        фоновые — на E-cores; при простое другого пула возможна миграция.
        """
        pool = self.p_cores if proc.core_pool == "P" else self.e_cores
        other = self.e_cores if proc.core_pool == "P" else self.p_cores

        def load(core):
            return core.count + len(core.queue)

        best = min(pool, key=load)
        if load(best) > 0:
            idle_other = min(other, key=load)
            if load(idle_other) == 0:
                return idle_other
        return best

    # Источник процессов + приём в систему (RAM / OOM)

    def arrival_process(self, kind: str):
        lam = self.cfg.lambda_sys if kind == "sys" else self.cfg.lambda_user
        if lam <= 0:
            return

        pclass = 0 if kind == "sys" else 1
        weight = 2.0 if kind == "sys" else 1.0

        while True:
            yield self.env.timeout(random.expovariate(lam))

            self.counters["arrived"] += 1
            self.counters[f"arrived_{kind}"] += 1

            profile = self._choose_profile(kind)
            footprint = MEMORY_FOOTPRINT_MB[profile] * (0.5 if kind == "sys" else 1.0)

            # 1) Проверка ёмкости ready queue
            if len(self.ready_queue) >= self.cfg.ready_queue_capacity:
                self.counters["rejected_queue"] += 1
                self._log("REJECT_QUEUE", kind=kind)
                continue

            # 2) Проверка оперативной памяти (admission control)
            if self.ram_used_mb + footprint > self.cfg.total_ram_mb:
                # OOM: освобождаем память, вытесняя самый объёмный готовый поток
                if self.ready_queue:
                    victim = max(self.ready_queue, key=lambda p: p.memory_mb)
                    self.ready_queue.remove(victim)
                    self.ram_used_mb -= victim.memory_mb
                    victim.outcome = "oom_killed"
                    self.counters["oom_killed"] += 1
                    self._log("OOM_KILL", victim)
                # повторная проверка
                if self.ram_used_mb + footprint > self.cfg.total_ram_mb:
                    self.counters["rejected_oom"] += 1
                    self._log("REJECT_OOM", kind=kind)
                    continue

            self.ram_used_mb += footprint

            service = self._sample_service_time(profile)
            hang = random.random() < self.cfg.hang_probability

            self.pid += 1
            proc = Proc(
                pid=self.pid,
                kind=kind,
                pclass=pclass,
                profile=profile,
                created=self.env.now,
                service=service,
                hang=hang,
                weight=weight,
                memory_mb=footprint,
            )

            self.ready_queue.append(proc)
            self.counters["accepted"] += 1
            self._log("ARRIVE", proc)

    # Диспетчер (поток планирования)

    def _channel_has_free_capacity(self, proc: Proc) -> bool:
        """Свободен ли исполнитель, нужный данному процессу."""
        if proc.profile == "CPU":
            return any(c.count == 0 for c in self.p_cores + self.e_cores)
        if proc.profile == "GPU":
            return self.gpu.count < self.gpu.capacity
        if proc.profile == "NET":
            return self.nic.count < self.nic.capacity
        return self.npu.count < self.npu.capacity

    def _select_dispatchable_index(self):
        """
        Первый процесс в порядке дисциплины очереди,
        чей исполнитель сейчас свободен.
        """
        q = self.ready_queue
        if not q:
            return None

        if self.cfg.policy.upper() == "PRIORITY":
            order = sorted(
                range(len(q)),
                key=lambda i: (q[i].pclass, -q[i].weight, q[i].created),
            )
        else:
            order = list(range(len(q)))

        for i in order:
            if self._channel_has_free_capacity(q[i]):
                return i
        return None

    def dispatcher(self, worker_id: int):
        """
        Поток планирования: передаёт процесс исполнителю ТОЛЬКО
        когда исполнитель свободен.
        Ожидание освобождения происходит в ready queue.
        """
        while True:
            idx = self._select_dispatchable_index()
            if idx is None:
                yield self.env.timeout(0.01)
                continue

            proc = self.ready_queue.pop(idx)

            if proc.wait_end is None:
                wait = self.env.now - proc.created
                proc.wait_end = self.env.now
                self.wait_records.append(
                    {"kind": proc.kind, "profile": proc.profile, "wait": wait}
                )
                if proc.kind == "sys":
                    self.wait_sys.append(wait)
                else:
                    self.wait_user.append(wait)

            self.counters["dispatches"] += 1
            self._log("DISPATCH", proc, worker=worker_id)

            yield self.env.timeout(self.cfg.context_switch)
            self.env.process(self.execute_process(proc))

    # Выполнение процесса

    def execute_process(self, proc: Proc):
        proc.handle = self.env.active_process

        if proc.hang:
            proc.hang_at = self.env.now + random.uniform(0.2, 0.8) * proc.service

        if proc.profile == "CPU":
            proc.core_pool = "P" if proc.pclass == 0 else "E"
            proc.remaining = proc.service
            status = yield from self._cpu_run(proc)
        elif proc.profile == "GPU":
            status = yield from self._gpu_run(proc)
        elif proc.profile == "NET":
            status = yield from self._channel_run(proc, self.nic, "busy_nic")
        else:
            status = yield from self._channel_run(proc, self.npu, "busy_npu")

        if status == "requeued":
            # процесс возвращён в ready queue после TDR-сброса GPU
            return

        # освобождение оперативной памяти
        self.ram_used_mb -= proc.memory_mb

        proc.end = self.env.now
        proc.outcome = status
        self.system_time_departed.append(proc.end - proc.created)

        if status == "completed":
            self.counters["served"] += 1
            self.counters[f"served_{proc.kind}"] += 1
            self._log("COMPLETE", proc)
        elif status == "killed_hang":
            self.counters["killed_hang"] += 1
            self._log("TERMINATE_HANG", proc)
        elif status == "killed_tdr_false":
            self.counters["killed_tdr_false"] += 1
            self.counters["false_positive_tdr"] += 1
            self._log("TERMINATE_TDR_FALSE", proc)

    def _cpu_run(self, proc: Proc):
        """
        Выполнение на CPU с квантованием и вытеснением:
        поток получает ядро на квант времени, затем уступает его.
        """
        cfg = self.cfg

        while proc.remaining > 1e-9:
            # deadlock: поток перестал подавать признаки активности
            if self.env.now >= proc.hang_at:
                yield self.env.timeout(cfg.tdr_timeout)
                return "killed_hang"

            core = self._pick_core(proc)
            req = core.request(priority=proc.pclass)
            yield req

            slice_t = min(cfg.cpu_quantum, proc.remaining)
            t0 = self.env.now
            yield self.env.timeout(slice_t)
            dt = self.env.now - t0

            if core in self.p_cores:
                self.busy_p += dt
            else:
                self.busy_e += dt

            core.release(req)
            proc.remaining -= slice_t

            if proc.remaining > 1e-9:
                self.counters["preemptions"] += 1
                yield self.env.timeout(cfg.context_switch)

        return "completed"

    def _gpu_run(self, proc: Proc):
        """
        Выполнение на GPU под контролем TDR.
        Зависание или слишком долгий kernel приводят к перезапуску драйвера;
        соседние GPU-процессы теряют контекст и возвращаются в ready queue.
        """
        cfg = self.cfg

        req = self.gpu.request(priority=proc.pclass)
        yield req
        self.gpu_active.add(proc)
        proc.tdr_interrupted = False

        t0 = self.env.now
        aborted = False
        status = "completed"

        try:
            if proc.hang:
                yield self.env.timeout(max(proc.hang_at - self.env.now, 0.0))
                # активность прекратилась — отсчёт TDR
                yield self.env.timeout(cfg.tdr_timeout)
                self._tdr_event(proc, false_positive=False)
                status = "killed_hang"
            elif proc.service > cfg.tdr_timeout:
                # здоровый, но долгий kernel: ложное срабатывание TDR
                yield self.env.timeout(cfg.tdr_timeout)
                self._tdr_event(proc, false_positive=True)
                status = "killed_tdr_false"
            else:
                yield self.env.timeout(proc.service)
        except simpy.Interrupt:
            aborted = True
            status = "requeued"

        # С этого момента процесс больше не мишень для последующих TDR-событий.
        # Ресурс GPU при этом всё ещё удерживается до release ниже,
        # поэтому сброс драйвера корректно блокирует канал.
        self.gpu_active.discard(proc)

        if status in ("killed_hang", "killed_tdr_false"):
            # перезапуск GPU-драйвера; поздние interrupt игнорируем
            try:
                yield self.env.timeout(cfg.gpu_reset_time)
            except simpy.Interrupt:
                pass

        self.busy_gpu += self.env.now - t0
        self.gpu.release(req)

        if aborted:
            self.counters["tdr_collateral"] += 1
            proc.retries += 1
            self.ready_queue.append(proc)
            self._log("TDR_REQUEUE", proc)

        return status

    def _tdr_event(self, culprit: Proc, false_positive: bool):
        """TDR: сброс GPU-драйвера с потерей контекста соседними процессами."""
        self.counters["tdr_events"] += 1
        if false_positive:
            self.counters["false_positive_tdr"] += 1
        self._log("TDR_EVENT", culprit, false_positive=false_positive)

        for other in list(self.gpu_active):
            if other is culprit:
                continue
            if other.handle is None or not other.handle.is_alive:
                continue
            if other.tdr_interrupted:
                # процесс уже прерван этим или предыдущим TDR — не дублируем
                continue
            other.tdr_interrupted = True
            other.handle.interrupt("tdr_reset")

    def _channel_run(self, proc: Proc, resource, busy_attr: str):
        """Выполнение на SmartNIC / NPU (потоковое, до завершения)."""
        cfg = self.cfg

        req = resource.request(priority=proc.pclass)
        yield req
        t0 = self.env.now

        if proc.hang:
            yield self.env.timeout(max(proc.hang_at - self.env.now, 0.0))
            yield self.env.timeout(cfg.tdr_timeout)
            status = "killed_hang"
        else:
            yield self.env.timeout(proc.service)
            status = "completed"

        setattr(self, busy_attr, getattr(self, busy_attr) + (self.env.now - t0))
        resource.release(req)
        return status

    # Мониторинг

    def monitor_process(self):
        while True:
            queue_len = len(self.ready_queue)

            p_busy = sum(c.count for c in self.p_cores)
            e_busy = sum(c.count for c in self.e_cores)
            gpu_busy = self.gpu.count
            nic_busy = self.nic.count
            npu_busy = self.npu.count

            # ждущие внутри каналов (очереди ресурсов)
            waiting = (
                    sum(len(c.queue) for c in self.p_cores)
                    + sum(len(c.queue) for c in self.e_cores)
                    + len(self.gpu.queue)
                    + len(self.nic.queue)
                    + len(self.npu.queue)
            )

            active = queue_len + waiting + p_busy + e_busy + gpu_busy + nic_busy + npu_busy

            self.monitor_time.append(self.env.now)
            self.queue_samples.append(queue_len)
            self.active_raw.append(active)
            self.active_capped.append(min(active, self.cfg.logical_processors))
            self.occ_samples["P_cores_busy"].append(p_busy)
            self.occ_samples["E_cores_busy"].append(e_busy)
            self.occ_samples["GPU_busy"].append(gpu_busy)
            self.occ_samples["NIC_busy"].append(nic_busy)
            self.occ_samples["NPU_busy"].append(npu_busy)

            yield self.env.timeout(self.cfg.monitor_dt)

    # Запуск и сбор результатов

    def run(self):
        self.env.process(self.arrival_process("sys"))
        self.env.process(self.arrival_process("user"))

        for worker_id in range(max(1, int(self.cfg.dispatcher_threads))):
            self.env.process(self.dispatcher(worker_id))

        self.env.process(self.monitor_process())
        self.env.run(until=self.cfg.sim_time)

        return self._collect_results()

    def _collect_results(self):
        def avg(values):
            return sum(values) / len(values) if values else 0.0

        cfg = self.cfg
        T = cfg.sim_time if cfg.sim_time > 0 else 1.0

        arrived = self.counters["arrived"]
        accepted = self.counters["accepted"]
        rejected_queue = self.counters["rejected_queue"]
        rejected_oom = self.counters["rejected_oom"]
        oom_killed = self.counters["oom_killed"]
        served = self.counters["served"]
        killed_hang = self.counters["killed_hang"]
        killed_false = self.counters["killed_tdr_false"]
        tdr_events = self.counters["tdr_events"]
        tdr_collateral = self.counters["tdr_collateral"]

        rejected = rejected_queue + rejected_oom
        lost = rejected + oom_killed + killed_hang + killed_false
        departed = served + oom_killed + killed_hang + killed_false

        W_sys = avg(self.wait_sys)
        W_user = avg(self.wait_user)
        W_avg = avg(self.wait_sys + self.wait_user)
        K_disc = (W_user / W_sys) if W_sys > 1e-9 else float("nan")

        utilization = {
            "util_p": self.busy_p / (cfg.num_p_cores * T),
            "util_e": self.busy_e / (cfg.num_e_cores * T),
            "util_cpu": (self.busy_p + self.busy_e) / (cfg.logical_processors * T),
            "util_gpu": self.busy_gpu / (cfg.gpu_queues * T),
            "util_nic": self.busy_nic / T,
            "util_npu": self.busy_npu / T,
        }

        lambda_eff = departed / T
        N_little = lambda_eff * avg(self.system_time_departed)

        false_rate = (killed_false / departed) if departed > 0 else 0.0

        metrics = {
            "policy": cfg.policy.upper(),
            "seed": cfg.seed,
            "sim_time": cfg.sim_time,
            "lambda_sys": cfg.lambda_sys,
            "lambda_user": cfg.lambda_user,
            "ready_queue_capacity": cfg.ready_queue_capacity,
            "tdr_timeout": cfg.tdr_timeout,
            "dispatcher_threads": cfg.dispatcher_threads,
            "arrived": arrived,
            "accepted": accepted,
            "rejected": rejected,
            "rejected_queue": rejected_queue,
            "rejected_oom": rejected_oom,
            "oom_killed": oom_killed,
            "served": served,
            "lost": lost,
            "killed_hang": killed_hang,
            "killed_tdr_false": killed_false,
            "tdr_events": tdr_events,
            "tdr_collateral": tdr_collateral,
            "dispatches": self.counters["dispatches"],
            "preemptions": self.counters["preemptions"],
            "P_refusal": rejected / arrived if arrived > 0 else 0.0,
            "throughput": served / T,
            "W_sys": W_sys,
            "W_user": W_user,
            "W_avg": W_avg,
            "K_discrimination": K_disc,
            "false_completion_rate": false_rate,
            "avg_queue_len": avg(self.queue_samples),
            "N_act_direct": avg(self.active_raw),
            "N_act_capped": avg(self.active_capped),
            "N_act_little": N_little,
        }
        metrics.update(utilization)

        waits_df = (
            pd.DataFrame(self.wait_records)
            if self.wait_records
            else pd.DataFrame(columns=["kind", "profile", "wait"])
        )

        if self.monitor_time:
            monitor_df = pd.DataFrame(
                {
                    "time": self.monitor_time,
                    "queue_len": self.queue_samples,
                    "active_raw": self.active_raw,
                    "active_capped": self.active_capped,
                    **self.occ_samples,
                }
            )
        else:
            monitor_df = pd.DataFrame(
                columns=[
                    "time", "queue_len", "active_raw", "active_capped",
                    "P_cores_busy", "E_cores_busy", "GPU_busy",
                    "NIC_busy", "NPU_busy",
                ]
            )

        return {
            "metrics": metrics,
            "utilization": utilization,
            "monitor": monitor_df,
            "waits": waits_df,
            "events": pd.DataFrame(self.events),
            "counters": dict(self.counters),
        }