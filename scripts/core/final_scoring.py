"""
定稿口径评分内核
================
逐字对应 AJS01261101RR《一种基于任务语义的大模型调用优化方法及系统》
发明-定稿.docx 的 Office Math 公式（p179 / p185 / p188 / p191）：

  式(1) S_dyn   = α·A_hist + β·max(0, 1 - T_avg/T_max) - γ·P_block
  式(2) N_eff   = Σ_{i=1}^{k} μ(x, x_i)·exp(-Δt_i / τ)
  式(3) ω_dyn   = ω_max·(1 - exp(-λ·N_eff))
  式(4) S_total = (1-ω_dyn)·S_stat + ω_dyn·S_dyn + c(R)·ln(T)/(N_eff + ε)

  c(R) 分段（说明书 §192 + 权利要求 6）：
      N_eff < θ_N（冷启动）且 R < θ_R（空闲内存率低于安全阈值）
          ⇒ 安全熔断，c(R) = c_min（趋近 0）
      否则 c(R) = c_normal

与旧工程口径的区别（旧口径仅作对照，不作为论文方法）：
  - 旧：EB = ε/(ln(T+1)+δ)，对所有候选为同一常数，且不乘 c(R)
  - 新：探索项随个体 N_eff 变化（UCB 式），随 T 增大而增大，并受 c(R) 熔断

定稿未给 ε、c_normal、μ 门控阈值的数值，本内核将其显式参数化，
由 exp/ 下的参数扫描给出标定依据；所有取值均写入结果 JSON，不隐含。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class FinalParams:
    # 式(3)
    w_max: float = 0.85
    lam: float = 0.20
    # 式(2)
    tau_hours: float = 168.0
    sim_gate: float = 0.0        # μ 低于该阈值截断为 0（定稿 §186 的阈值截断）
    # 冷启动与熔断
    n_threshold: float = 0.5
    r_threshold: float = 0.15
    c_normal: float = 1.0
    c_min: float = 0.0
    # 式(4) 防零项与标定
    eps: float = 1.0
    clip: bool = True            # 是否把 S_total 截断到 [0,1]（定稿未写，工程实现有）

    def as_dict(self) -> Dict:
        return asdict(self)


def compute_n_eff(
    logs: List,
    now: float,
    tau_hours: float = 168.0,
    sim_func: Optional[Callable] = None,
    sim_gate: float = 0.0,
) -> float:
    """式(2)：意图门控 + 时间指数衰减的经验累积量。

    logs 元素需具备 timestamp（秒）字段；sim_func(log) 返回 μ(x, x_i)∈[0,1]。
    sim_gate>0 时按定稿 §186 做低相关记录阈值截断。
    """
    if not logs:
        return 0.0
    total = 0.0
    for log in logs:
        hours_ago = max(0.0, (now - float(log.timestamp)) / 3600.0)
        decay = math.exp(-hours_ago / tau_hours)
        mu = 1.0 if sim_func is None else float(sim_func(log))
        if mu < sim_gate:
            mu = 0.0
        total += mu * decay
    return total


def compute_omega(n_eff: float, w_max: float = 0.85, lam: float = 0.20) -> float:
    """式(3)：动态经验置信权重。"""
    return float(min(1.0, w_max * (1.0 - math.exp(-lam * n_eff))))


def safety_factor(n_eff: float, R: float, p: FinalParams) -> Tuple[float, bool, bool]:
    """返回 (c(R), 是否冷启动, 是否触发安全熔断)。"""
    cold = n_eff < p.n_threshold
    tripped = cold and (float(R) < p.r_threshold)
    c_r = p.c_min if tripped else p.c_normal
    return c_r, cold, tripped


def exploration_term(T: int, n_eff: float, R: float, p: FinalParams) -> Tuple[float, float, bool, bool]:
    """式(4) 第三项：c(R)·ln(T)/(N_eff+ε)。"""
    c_r, cold, tripped = safety_factor(n_eff, R, p)
    T = max(1, int(T))
    term = c_r * math.log(T) / (n_eff + p.eps)
    return term, c_r, cold, tripped


def s_total(s_stat: float, s_dyn: float, n_eff: float, T: int, R: float,
            p: FinalParams) -> Dict:
    """式(3)+(4)：完整融合，返回可审计的分量。"""
    omega = compute_omega(n_eff, p.w_max, p.lam)
    term, c_r, cold, tripped = exploration_term(T, n_eff, R, p)
    base = (1.0 - omega) * float(s_stat) + omega * float(s_dyn)
    raw = base + term
    final = max(0.0, min(1.0, raw)) if p.clip else raw
    return {
        "s_stat": round(float(s_stat), 6),
        "s_dyn": round(float(s_dyn), 6),
        "n_eff": round(float(n_eff), 6),
        "omega_dyn": round(omega, 6),
        "T": int(T),
        "R": round(float(R), 6),
        "c_R": round(c_r, 6),
        "cold_start": cold,
        "circuit_breaker": tripped,
        "explore_term": round(term, 6),
        "base": round(base, 6),
        "s_total_raw": round(raw, 6),
        "s_total": round(final, 6),
    }


def s_dyn_from_components(a_hist: float, t_avg: float, t_max: float,
                          p_block: float, alpha: float, beta: float,
                          gamma: float, clip: bool = True) -> float:
    """式(1)：由三指标直接计算动态执行评估值（供独立核验用）。"""
    t_max = max(float(t_max), 1e-9)
    lat = max(0.0, 1.0 - float(t_avg) / t_max)
    raw = alpha * float(a_hist) + beta * lat - gamma * float(p_block)
    return max(0.0, min(1.0, raw)) if clip else raw


def legacy_exploration_bonus(T: int, epsilon: float = 0.15, delta: float = 0.5) -> float:
    """旧工程口径 EB = ε/(ln(T+1)+δ)，仅用于对照。"""
    return epsilon / (math.log(max(1, T) + 1) + delta)
