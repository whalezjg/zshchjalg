"""
optimizer.py —— 寻优核心（加权粒子群 / 多目标粒子群）

参考 D:/project/zshchj/fccchjalg 的 PSO 设计，基于指定 model_id 的
粒径/能耗 SVR 与 scaler 进行工艺参数寻优。

寻优目标:
    obj1 = |预测粒径 - 目标粒径|   （尽量贴近 target_size）
    obj2 = 预测能耗                （尽量低）

算法:
    weighted —— 加权粒子群: fitness = α*obj1_norm + (1-α)*obj2_norm
    mopso    —— 多目标粒子群: Pareto 档案 + 拥挤度剪枝，返回前沿解集
    epsilon  —— ε-约束 + SLSQP: min 预测能耗 s.t. |预测粒径-target| ≤ δ，
                δ 取 target 的 1%~4% 多档，得到不同容差下的能耗最优解集

对外 params 配置使用英文 key（见 common.PARAM_SCHEMA），
例如 sic3203 / prc3101 / solid_content / gun_count / viscosity。
锁定参数(locked=true)固定为 value；未锁定参数在 [lower, upper] 内寻优。
喷嘴等展示参数(nozzle_31_count/nozzle_33_count)不参与模型，仅回显。

对外字段（返回）均为英文：
    model_id / algorithm / alpha / target_size
    optimized_parameters: [{name, value, locked}]
    predicted_particle_size_um / predicted_energy_consumption / pareto_solutions
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from services.predictor import RunBundle
from services.common import PARAM_BY_KEY, MODEL_KEYS
from services.log_util import get_logger

log = get_logger("optimizer")

W, C1, C2 = 0.5, 2.0, 2.0       # PSO 超参（惯性/个体/全局学习因子）
DEFAULT_ARCHIVE = 60            # Pareto 档案容量
EPS = 1e-9
INT_FEATURE_KEYS = {"gun_count"}  # 离散特征（喷枪数量取整）

# ε-约束法（epsilon）参数
DELTA_RATIOS = (0.01, 0.02, 0.03, 0.04)  # 粒径容差 = target * ratio
SQP_SCREEN = 1024                         # 确定性全局筛选点数（Sobol）
SQP_STARTS = 8                            # 局部精修起点个数


def _round_int_feature(x, keys):
    """离散特征取整（gun_count -> 整数），支持 1D / 2D"""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        for i, k in enumerate(keys):
            if k in INT_FEATURE_KEYS:
                x[i] = np.round(x[i])
        return x
    for i, k in enumerate(keys):
        if k in INT_FEATURE_KEYS:
            x[:, i] = np.round(x[:, i])
    return x


class ParamSolver:
    """按参数配置在模型特征空间求解"""

    def __init__(self, bundle: RunBundle, param_configs: list):
        self.bundle = bundle
        # 特征英文 key 顺序（与特征列一一对应）
        self.feature_keys = bundle.config.get("feature_key_order") or list(MODEL_KEYS)
        self.n_features = len(self.feature_keys)

        self.lb = np.full(self.n_features, np.nan)
        self.ub = np.full(self.n_features, np.nan)
        self.fixed = np.zeros(self.n_features, dtype=bool)
        self.fixed_val = np.zeros(self.n_features)
        self.param_map = {}       # feature key -> config
        self.display = []         # 不参与寻优的展示参数（喷嘴等）

        bounds_default = bundle.feature_bounds  # {数据集列名: [min,max]}
        col_by_key = dict(zip(self.feature_keys, bundle.feature_columns))

        # 先解析全部配置
        for cfg in param_configs:
            name = cfg.get("name", "")
            if name in self.feature_keys:
                self.param_map[name] = cfg
            else:
                # 非模型特征（如喷嘴展示参数 nozzle_31_count 等）仅回显
                self.display.append(cfg)

        # 逐特征生成边界/固定值
        for i, key in enumerate(self.feature_keys):
            col = col_by_key[key]
            lo_d, hi_d = bounds_default.get(col, [None, None])
            cfg = self.param_map.get(key)
            if cfg is None:
                if lo_d is None or hi_d is None:
                    raise ValueError(f"feature '{key}'({col}) has no config and no data bounds")
                self.lb[i], self.ub[i] = float(lo_d), float(hi_d)
                continue

            locked = bool(cfg.get("locked", False))
            has_val = cfg.get("value") is not None
            has_bounds = cfg.get("lower") is not None or cfg.get("upper") is not None
            if locked or (has_val and not has_bounds):
                v = float(cfg["value"])
                self.fixed[i] = True
                self.fixed_val[i] = v
                self.lb[i] = self.ub[i] = v
            else:
                lo = cfg.get("lower", lo_d)
                hi = cfg.get("upper", hi_d)
                if lo is None or hi is None:
                    raise ValueError(f"parameter '{key}' unlocked but no lower/upper")
                self.lb[i], self.ub[i] = float(lo), float(hi)

        if np.any(np.isnan(self.lb)) or np.any(np.isnan(self.ub)):
            raise ValueError("some features have no valid bounds")

    def _snap(self, X):
        """限制边界 + 锁定固定 + 离散取整（1D/2D 兼容）"""
        X = np.clip(X, self.lb, self.ub)
        if self.fixed.any():
            X = X.copy()
            if X.ndim == 1:
                X[self.fixed] = self.fixed_val[self.fixed]
            else:
                X[:, self.fixed] = self.fixed_val[self.fixed]
        X = _round_int_feature(X, self.feature_keys)
        return np.clip(X, self.lb, self.ub)

    def _predict_batch(self, X_raw):
        """批量预测（返回真实尺度粒径/能耗数组）"""
        Xs = self.bundle.scaler_X.transform(X_raw)
        ps = self.bundle.particle_model.predict(Xs)
        es = self.bundle.energy_model.predict(Xs)
        size = self.bundle.scaler_y.inverse_transform(ps.reshape(-1, 1)).ravel()
        energy = self.bundle.scaler_energy.inverse_transform(es.reshape(-1, 1)).ravel()
        return size, energy

    # ---------- 内部优化器 ----------
    def _optimize(self, algorithm, alpha, target_size, max_iter, num_particles):
        D = self.n_features
        X = self._snap(np.random.uniform(self.lb, self.ub, size=(num_particles, D)))
        V = np.zeros_like(X)
        size0, energy0 = self._predict_batch(X)
        err0 = np.abs(size0 - target_size)

        if algorithm == "weighted":
            e_min, e_max = energy0.min(), energy0.max()
            err_min, err_max = err0.min(), err0.max()
            en_span, er_span = e_max - e_min + EPS, err_max - err_min + EPS

            def fitness(err, energy):
                fn = (energy - e_min) / en_span
                sn = (err - err_min) / er_span
                return alpha * sn + (1 - alpha) * fn

            pbest_X = X.copy()
            pbest_f = fitness(err0, energy0)
            g_idx = int(np.argmin(pbest_f))
            gbest_X = X[g_idx].copy()
            gbest_f = pbest_f[g_idx]

            for _ in range(max_iter):
                r1, r2 = np.random.rand(num_particles, D), np.random.rand(num_particles, D)
                V = W * V + C1 * r1 * (pbest_X - X) + C2 * r2 * (gbest_X - X)
                X = self._snap(X + V)
                sz, en = self._predict_batch(X)
                er = np.abs(sz - target_size)
                f = fitness(er, en)
                better = f < pbest_f
                pbest_X[better] = X[better]
                pbest_f[better] = f[better]
                gi = int(np.argmin(f))
                if f[gi] < gbest_f:
                    gbest_X, gbest_f = X[gi].copy(), f[gi]

            best_raw = gbest_X
            best_size, best_energy = self._predict_batch(best_raw.reshape(1, -1))
            return best_raw, float(best_size[0]), float(best_energy[0]), None

        # ---- MOPSO ----
        archive = []
        pbest_X = X.copy()
        pbest_obj = np.stack([err0, energy0], axis=1)

        def dominates(a, b):
            return np.all(a <= b - EPS) or (np.all(a <= b + EPS) and np.any(a < b - EPS))

        def update_archive(new_obj, new_pos):
            nonlocal archive
            to_remove = []
            for i, (o, p) in enumerate(archive):
                if dominates(new_obj, o):
                    to_remove.append(i)
                elif dominates(o, new_obj):
                    return
            archive = [it for idx, it in enumerate(archive) if idx not in to_remove]
            archive.append((new_obj.copy(), new_pos.copy()))
            if len(archive) > DEFAULT_ARCHIVE:
                archive = _crowding_prune(archive, DEFAULT_ARCHIVE)

        for i in range(num_particles):
            update_archive(pbest_obj[i], pbest_X[i])

        for _ in range(max_iter):
            for i in range(num_particles):
                if archive:
                    g = archive[int(np.random.randint(len(archive)))][1]
                else:
                    g = pbest_X[i]
                r1, r2 = np.random.rand(D), np.random.rand(D)
                V[i] = W * V[i] + C1 * r1 * (pbest_X[i] - X[i]) + C2 * r2 * (g - X[i])
                X[i] = self._snap(X[i] + V[i])

            sz, en = self._predict_batch(X)
            objs = np.stack([np.abs(sz - target_size), en], axis=1)
            for i in range(num_particles):
                if dominates(objs[i], pbest_obj[i]) or np.allclose(objs[i], pbest_obj[i]):
                    pbest_obj[i] = objs[i].copy()
                    pbest_X[i] = X[i].copy()
                update_archive(objs[i], X[i])

        archive = _crowding_prune(archive, DEFAULT_ARCHIVE * 2)
        archive.sort(key=lambda t: (t[0][1], t[0][0]))
        front = []
        for o, p in archive:
            sz, en = self._predict_batch(p.reshape(1, -1))
            front.append({
                "optimized_parameters": p.tolist(),
                "particle_size_um": round(float(sz[0]), 4),
                "energy_consumption": round(float(en[0]), 4),
                "size_error": round(float(o[0]), 4),
            })
        if archive:
            _, best = min(
                archive,
                key=lambda t: alpha * (t[0][0] / (t[0][0] + t[0][1] + EPS))
                + (1 - alpha) * (t[0][1] / (t[0][0] + t[0][1] + EPS)),
            )
            best_raw = best
            best_size, best_energy = self._predict_batch(best_raw.reshape(1, -1))
        else:
            best_raw = pbest_X[0]
            best_size, best_energy = self._predict_batch(best_raw.reshape(1, -1))
        return best_raw, float(best_size[0]), float(best_energy[0]), front

    # ---------- 白盒: ε-约束 + SLSQP ----------
    def _optimize_epsilon(self, alpha, target_size, tolerance=None, max_iter=200):
        """
        min 预测能耗
        s.t. |预测粒径 - target| <= δ 且 lb <= x <= ub

        δ 未指定时按 target 的 1%~4% 生成多档，逐档求解，得到
        "不同粒径容差下的最低能耗解" 作为近似 Pareto 解集。
        全过程无随机数（Sobol 采样 scramble=False），结果可复现。
        """
        # 只对真正可动的维度做优化
        free = (~self.fixed) & (self.ub - self.lb > 1e-12)
        if not free.any():
            x = self.fixed_val.copy()
            s, e = self._predict_batch(x.reshape(1, -1))
            return x, float(s[0]), float(e[0]), None

        lb_f, ub_f = self.lb[free], self.ub[free]
        span = np.maximum(ub_f - lb_f, 1e-12)
        idx = np.where(free)[0]

        # 基准向量: 锁定项取锁定值，上下界相等的离散项取边界值，其余由 u 覆盖
        base = np.where(self.fixed, self.fixed_val, self.lb).astype(float)

        # 归一化到 [0,1] 空间求解：原始变量量纲差异极大(0.03~40)，
        # 直接对原值做数值差分会因步长与尺度失配导致梯度失真、SLSQP 停滞
        def to_full(u):
            x = base.copy()
            x[idx] = lb_f + np.clip(u, 0.0, 1.0) * span
            return x

        def predict_x(x):
            s, e = self._predict_batch(np.asarray(x).reshape(1, -1))
            return float(s[0]), float(e[0])

        def predict(u):
            return predict_x(to_full(u))

        # 确定性全局筛选: Sobol 撒点后按预测能耗排序，取最优的若干个作为局部精修起点
        try:
            sob = qmc.Sobol(d=len(idx), scramble=False)
            grid = sob.random(SQP_SCREEN)
        except Exception:  # 极端情况下退化为均匀网格
            grid = np.linspace(0.0, 1.0, SQP_SCREEN).reshape(-1, len(idx))
        Xg = np.array([to_full(u) for u in grid])
        _, eg = self._predict_batch(Xg)
        starts = grid[np.argsort(eg)[:SQP_STARTS]]
        starts = np.vstack([starts, np.full((1, len(idx)), 0.5)])

        obj_bounds = [(0.0, 1.0)] * len(idx)
        opts = {"maxiter": int(max_iter), "ftol": 1e-10, "eps": 1e-4}
        energy_obj = lambda u: predict(u)[1]

        if tolerance is not None:
            deltas = [float(tolerance)]
        else:
            deltas = [float(target_size) * r for r in DELTA_RATIOS]

        solutions = []
        for delta in deltas:
            cons = [
                {"type": "ineq", "fun": lambda u, d=delta: predict(u)[0] - (target_size - d)},
                {"type": "ineq", "fun": lambda u, d=delta: (target_size + d) - predict(u)[0]},
            ]
            best = None
            for u0 in starts:
                res = minimize(
                    energy_obj, u0, method="SLSQP",
                    bounds=obj_bounds, constraints=cons, options=opts,
                )
                if not res.success:
                    continue
                s, e = predict(res.x)
                # 取整后复核约束，避免整数参数把解推出容差
                x_snap = self._snap(to_full(res.x))
                s2, e2 = predict_x(x_snap)
                if abs(s2 - target_size) <= delta + 1e-6 and e2 <= e + 1e-6:
                    xk, sk, ek = x_snap, s2, e2
                else:
                    xk, sk, ek = to_full(res.x), s, e
                if abs(sk - target_size) > delta + 1e-6:
                    continue
                if best is None or ek < best[2]:
                    best = (np.asarray(xk, dtype=float).copy(), sk, ek)
            if best is not None:
                solutions.append(best)

        # 全部不可行时，退化为光滑加权目标（保证有输出）
        if not solutions:
            s0 = np.array([predict(u)[0] for u in starts])
            e0 = np.array([predict(u)[1] for u in starts])
            e_lo, e_hi = e0.min(), e0.max()
            span_e = e_hi - e_lo + EPS

            def fallback(u):
                s, e = predict(u)
                return (alpha * abs(s - target_size) / max(abs(target_size), EPS)
                        + (1 - alpha) * (e - e_lo) / span_e)

            best = None
            for u0 in starts:
                res = minimize(fallback, u0, method="SLSQP",
                               bounds=obj_bounds, options=opts)
                if best is None or res.fun < best[0]:
                    best = (res.fun, res.x)
            x_full = self._snap(to_full(best[1]))
            s, e = predict_x(x_full)
            solutions.append((x_full, s, e))

        # 组装前沿（结构与其他算法一致，相同解去重）
        front = []
        records = []
        seen = set()
        for x_raw, _, _ in solutions:
            x_full = self._snap(np.asarray(x_raw, dtype=float))
            key = tuple(np.round(x_full, 4))
            if key in seen:
                continue
            seen.add(key)
            s2, e2 = predict_x(x_full)
            records.append((x_full, s2, e2))
            front.append({
                "optimized_parameters": x_full.tolist(),
                "particle_size_um": round(float(s2), 4),
                "energy_consumption": round(float(e2), 4),
                "size_error": round(abs(float(s2) - target_size), 4),
            })

        # 按 alpha 从候选中挑推荐解（与 MOPSO 同一规则）
        def score(rec):
            err = abs(rec[1] - target_size)
            return alpha * err / (err + rec[2] + EPS) + (1 - alpha) * rec[2] / (err + rec[2] + EPS)

        best_raw, best_size, best_energy = min(records, key=score)
        return best_raw, best_size, best_energy, front

    # ---------- 对外接口 ----------
    def solve(self, algorithm, alpha, target_size, max_iter=200, num_particles=100,
              tolerance=None):
        if algorithm not in ("weighted", "mopso", "epsilon"):
            raise ValueError(f"unknown algorithm: {algorithm} (weighted / mopso / epsilon)")
        alpha = float(alpha)
        if not (0 <= alpha <= 1):
            raise ValueError("alpha (particle weight) must be in [0,1]")

        if algorithm == "epsilon":
            best_raw, best_size, best_energy, pareto = self._optimize_epsilon(
                alpha, float(target_size), tolerance, int(max_iter),
            )
        else:
            best_raw, best_size, best_energy, pareto = self._optimize(
                algorithm, alpha, target_size, int(max_iter), int(num_particles),
            )
        best_raw = best_raw.tolist()
        log.info("寻优完成 | algorithm=%s alpha=%.2f target_size=%s | 预测粒径=%.4f 预测能耗=%.4f | 前沿解=%s",
                 algorithm, alpha, target_size, best_size, best_energy,
                 len(pareto) if pareto else 0)

        optimized = []
        for key, v in zip(self.feature_keys, best_raw):
            cfg = self.param_map.get(key)
            optimized.append({
                "name": key,
                "value": round(float(v), 4),
                "locked": bool(cfg.get("locked", False)) if cfg else False,
            })
        for cfg in self.display:  # 展示参数原样回显（英文 key）
            optimized.append({
                "name": cfg.get("name", ""),
                "value": cfg.get("value", None),
                "locked": bool(cfg.get("locked", False)),
            })

        return {
            "algorithm": algorithm,
            "alpha": alpha,
            "target_size": float(target_size),
            "optimized_parameters": optimized,
            "predicted_particle_size_um": round(best_size, 4),
            "predicted_energy_consumption": round(best_energy, 4),
            "pareto_solutions": pareto,
        }


def _crowding_prune(archive, max_size):
    """按拥挤度剪枝 Pareto 档案"""
    if len(archive) <= max_size:
        return archive
    n = len(archive)
    n_obj = 2
    dist = np.zeros(n)
    for dim in range(n_obj):
        order = np.argsort([it[0][dim] for it in archive])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        rng = archive[order[-1]][0][dim] - archive[order[0]][0][dim] + EPS
        for k in range(1, n - 1):
            dist[order[k]] += (archive[order[k + 1]][0][dim] - archive[order[k - 1]][0][dim]) / rng
    keep = np.argsort(dist)[::-1][:max_size]
    return [archive[i] for i in sorted(keep)]


def optimize(model_id, algorithm, alpha, target_size, max_iter=200,
             num_particles=100, param_configs=None, tolerance=None):
    """执行寻优，返回结构见 ParamSolver.solve()"""
    log.info("寻优开始 | model_id=%s algorithm=%s alpha=%s target_size=%s max_iter=%s num_particles=%s tolerance=%s | 参数配置=%s",
             model_id, algorithm, alpha, target_size, max_iter, num_particles, tolerance,
             param_configs)
    bundle = RunBundle(model_id)
    solver = ParamSolver(bundle, param_configs or [])
    log.info("特征边界已生成 | 特征=%s lb=%s ub=%s", solver.feature_keys,
             solver.lb.tolist(), solver.ub.tolist())
    result = solver.solve(algorithm, alpha, target_size, max_iter, num_particles, tolerance)
    result["model_id"] = model_id
    return result
