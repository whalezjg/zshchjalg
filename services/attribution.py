"""
attribution.py —— 目标偏差归因（根因分析）

场景: 给定一套工艺参数，预测粒径与标准值（如 76μm）偏差较大，
      定位是哪些参数造成的、各占多大责任、能怎么调。

偏差恒等式（不漏项）:
    y - target = (y - y_hat) + (y_hat - y_hat(x_ref)) + (y_hat(x_ref) - target)
    实测偏差      模型误差        参数可归因              基准偏移

归因算法: 积分梯度 IG（唯一口径）
    IG_i = (x_i - x_ref_i) * ∫_0^1 ∂f/∂x_i dα
    完备性: Σ IG_i = y_hat(x) - y_hat(x_ref)

灵敏度: 对每个参数做 ±5% 扰动，记录粒径/能耗的相对变化幅度。
    与 IG 互补——IG 回答"已经偏了多少、谁的责任"，灵敏度回答"动它有多大效果"。

输出: 责任最大的前 K 个参数（含贡献、占比、灵敏度、建议值）+ 一段自然语言结论。

参照点 x_ref 优先级:
    1. reference.values（用户指定的标准工况）
    2. reference.product -> 数据库同产品中位数
    3. 数据库最新数据集全量中位数
    4. 训练特征边界中点（兜底）

共线处理: |相关系数| >= 0.95 的参数合并成组，组内不单独排序。
"""
import numpy as np

from services.common import (
    MODEL_KEYS, PARAM_BY_KEY, load_dataset_from_db, latest_dataset_id,
    resolve_model_feature_columns,
)
from services.predictor import RunBundle
from services.log_util import get_logger

log = get_logger("attribution")

COLLINEAR_R = 0.95          # 共线合并阈值
DEFAULT_TOP_K = 5           # 默认返回参数个数
SENSITIVITY_PCT = 5.0       # 灵敏度扰动幅度（%）
BASELINE_TOL = 1.0          # 基准偏移告警阈值（μm）

# 操作侧可调参数（其余为物料/上游参数）
CONTROLLABLE_KEYS = {"sic3203", "sic1014", "sic3204", "prc3101", "fi3108",
                     "sic1008", "sic1009"}
INT_KEYS = {"gun_count"}


# ============================================================
# 模型
# ============================================================
class _Model:
    """封装一次训练产物，提供粒径/能耗预测与解析梯度"""

    def __init__(self, model_id):
        self.bundle = RunBundle(model_id)
        self.model_id = model_id
        self.keys = list(self.bundle.feature_key_order or MODEL_KEYS)
        self.cols = list(self.bundle.feature_columns)
        self._svr = self.bundle.particle_model
        self._svr_energy = self.bundle.energy_model
        self.scaler_X = self.bundle.scaler_X
        self.scaler_y = self.bundle.scaler_y
        self.scaler_energy = self.bundle.scaler_energy

    def predict(self, X):
        """批量预测粒径（真实尺度）"""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        p = self._svr.predict(self.scaler_X.transform(X))
        return self.scaler_y.inverse_transform(p.reshape(-1, 1)).ravel()

    def predict_one(self, x):
        return float(self.predict(x)[0])

    def predict_energy_one(self, x):
        """单点预测能耗（真实尺度）"""
        Xs = self.scaler_X.transform(np.asarray(x, dtype=float)[None, :])
        p = self._svr_energy.predict(Xs)
        return float(self.scaler_energy.inverse_transform(p.reshape(-1, 1)).ravel()[0])

    def grad(self, x):
        """RBF 核 SVR 对粒径的解析梯度（原始尺度）

        support_vectors_ 已在训练时的标准化空间，不可再次 transform。
        """
        sv = self._svr.support_vectors_
        alpha = self._svr.dual_coef_[0]
        gamma = self._svr._gamma
        xs = self.scaler_X.transform(np.asarray(x, dtype=float)[None, :])
        diff = sv - xs
        K = np.exp(-gamma * np.sum(diff ** 2, axis=1))
        g = 2.0 * gamma * (alpha * K) @ diff
        return g / self.scaler_X.scale_ * self.scaler_y.scale_

    def bounds(self, key):
        col = self.cols[self.keys.index(key)]
        lo, hi = self.bundle.feature_bounds[col]
        return float(lo), float(hi)


def _label(key):
    p = PARAM_BY_KEY.get(key)
    return p["name_zh"] if p else key


# ============================================================
# 参照工况
# ============================================================
def _midpoint_reference(m):
    return np.array([(sum(m.bounds(k)) / 2.0) for k in m.keys], dtype=float)


def _find_product_col(df):
    for c in df.columns:
        name = str(c).lower()
        if "样品" in str(c) or "产品" in str(c) or "product" in name or "sample_name" in name:
            return c
    return None


def _build_reference(m, reference, dataset_id):
    """返回 (x_ref, source_info, warning)"""
    reference = reference or "auto"

    if isinstance(reference, dict) and reference.get("values"):
        vals = reference["values"]
        miss = [k for k in m.keys if k not in vals]
        if miss:
            raise ValueError(f"reference.values missing keys: {miss}")
        return (np.array([float(vals[k]) for k in m.keys], dtype=float),
                {"source": "user_provided", "n": None}, None)

    product = reference.get("product") if isinstance(reference, dict) else None

    try:
        import pandas as pd
        did = int(dataset_id) if dataset_id is not None else latest_dataset_id()
        df = load_dataset_from_db(did)
        fcols = resolve_model_feature_columns(df)
        num = df[fcols].apply(pd.to_numeric, errors="coerce").dropna()

        if product and _find_product_col(df) is not None:
            pcol = _find_product_col(df)
            mask = df.loc[num.index, pcol].astype(str).str.contains(str(product), na=False)
            if mask.sum() >= 3:
                num = num.loc[mask[mask].index]

        if len(num) < 3:
            raise ValueError(f"too few rows for reference: {len(num)}")

        info = {
            "source": "same_product_median" if product else "dataset_median",
            "dataset_id": did,
            "product": product,
            "n": int(len(num)),
        }
        return num.median().values.astype(float), info, None

    except Exception as e:
        return _midpoint_reference(m), {"source": "bounds_midpoint", "n": None}, \
            f"reference fallback to feature bounds midpoint: {e}"


# ============================================================
# 共线分组
# ============================================================
def _collinear_groups(m, dataset_id):
    """返回 (groups, info)，groups 为 list[list[特征下标]]"""
    single = [[i] for i in range(len(m.keys))]
    try:
        import pandas as pd
        did = int(dataset_id) if dataset_id is not None else latest_dataset_id()
        df = load_dataset_from_db(did)
        fcols = resolve_model_feature_columns(df)
        num = df[fcols].apply(pd.to_numeric, errors="coerce").dropna()
        if len(num) < 10:
            return single, {"source": "none", "reason": "too few rows"}

        corr = num.corr().abs().values
        n = len(fcols)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        merged = []
        for i in range(n):
            for j in range(i + 1, n):
                if corr[i, j] >= COLLINEAR_R:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri
                    merged.append({"members": [m.keys[i], m.keys[j]],
                                   "r": round(float(corr[i, j]), 4)})

        buckets = {}
        for i in range(n):
            buckets.setdefault(find(i), []).append(i)
        groups = sorted(buckets.values(), key=lambda g: g[0])
        return groups, {"source": "dataset_correlation", "dataset_id": did,
                        "threshold": COLLINEAR_R, "merged_pairs": merged}
    except Exception as e:
        return single, {"source": "none", "reason": str(e)}


# ============================================================
# 积分梯度
# ============================================================
def _ig(m, x, x_ref, steps=64):
    """沿 x_ref -> x 直线路径对梯度积分，返回每个参数的贡献（μm）"""
    trapz = getattr(np, "trapezoid", np.trapz)
    alphas = np.linspace(0.0, 1.0, int(steps) + 1)
    grads = np.array([m.grad(x_ref + a * (x - x_ref)) for a in alphas])
    return (x - x_ref) * trapz(grads, alphas, axis=0)


# ============================================================
# 灵敏度（±pct% 扰动）
# ============================================================
def _sensitivity(m, x, pct=SENSITIVITY_PCT):
    """对每个参数做 ±pct% 扰动，返回粒径/能耗的最大相对变化（%）"""
    base_size = m.predict_one(x)
    base_energy = m.predict_energy_one(x)
    out = {}
    for j, k in enumerate(m.keys):
        ds = de = 0.0
        for sign in (1.0 + pct / 100.0, 1.0 - pct / 100.0):
            xx = np.array(x, dtype=float)
            xx[j] = xx[j] * sign
            if abs(x[j]) > 1e-12:
                ds = max(ds, abs((m.predict_one(xx) - base_size) / base_size * 100))
                de = max(de, abs((m.predict_energy_one(xx) - base_energy) / base_energy * 100))
        out[k] = {"size_pct": round(ds, 3), "energy_pct": round(de, 3)}
    return out


# ============================================================
# 反事实（单参数二分搜索）
# ============================================================
def _counterfactual_one(m, x, j, target):
    """固定其他参数，二分搜索使预测达到 target 的取值；不可达返回 None"""
    key = m.keys[j]
    lo, hi = m.bounds(key)

    def g(v):
        xx = np.array(x, dtype=float)
        xx[j] = v
        return m.predict_one(xx) - target

    a, b = lo, hi
    ga, gb = g(a), g(b)
    if ga * gb > 0:
        # 区间内无法达标，取更接近目标的端点作为"尽量调"的建议
        val = a if abs(ga) <= abs(gb) else b
        if key in INT_KEYS:
            val = float(round(val))
        xx = np.array(x, dtype=float)
        xx[j] = val
        exp = m.predict_one(xx)
        reached = abs(exp - target) <= 0.05
        return {"suggested": round(float(val), 4),
                "delta": round(float(val - x[j]), 4),
                "expected_size": round(float(exp), 4),
                "reached": reached,
                "gap": round(float(target - exp), 4)}

    for _ in range(70):
        mid = (a + b) / 2.0
        if g(a) * g(mid) <= 0:
            b = mid
        else:
            a = mid
    val = (a + b) / 2.0
    if key in INT_KEYS:
        val = float(round(val))

    xx = np.array(x, dtype=float)
    xx[j] = val
    expected = m.predict_one(xx)
    # 离散取整后可能不达标，允许 0.05μm 容差
    if abs(expected - target) > 0.05:
        return None
    return {"suggested": round(float(val), 4),
            "delta": round(float(val - x[j]), 4),
            "expected_size": round(float(expected), 4),
            "reached": True,
            "gap": 0.0}


# ============================================================
# 自然语言结论
# ============================================================
def _fmt(v, nd=2):
    return f"{v:.{nd}f}"


def _build_conclusion(rows, target, predicted, observed, total_dev, dec, cf_map):
    """生成一段可直接展示给工艺人员的结论文字"""
    if not rows:
        return "本次未识别出明显的责任参数。"

    # 1) 主要影响因素（累计占比达 70% 或贡献≥0.02μm，最多 3 个）
    picked, acc = [], 0.0
    for r in rows:
        if abs(r["contribution_um"]) < 0.02:
            continue
        picked.append(r)
        acc += r["share"]
        if acc >= 0.7 or len(picked) >= 3:
            break

    parts = []
    for r in picked:
        side = "偏高" if r["deviation"] > 0 else "偏低"
        eff = "拉低" if r["contribution_um"] < 0 else "拉高"
        parts.append(
            f"{r['label_zh']}{side} {_fmt(abs(r['deviation']))}，"
            f"使粒径{eff} {_fmt(abs(r['contribution_um']))}μm"
        )
    head = "；".join(parts) if parts else "各参数偏离幅度均较小"

    # 2) 偏差汇总（区分实测偏差与预测偏差）
    pred_dev = predicted - target
    if observed is not None:
        side = "偏低" if total_dev < 0 else "偏高"
        summary = (f"这批实测 {_fmt(observed)}μm，较标准 {_fmt(target)}μm "
                   f"{side} {_fmt(abs(total_dev))}μm；模型预测 {_fmt(predicted)}μm，"
                   f"与实测相差 {_fmt(abs(observed - predicted))}μm")
    else:
        side = "偏低" if pred_dev < 0 else "偏高"
        summary = (f"上述因素共同导致粒径预测值 {_fmt(predicted)}μm，"
                   f"较标准 {_fmt(target)}μm {side} {_fmt(abs(pred_dev))}μm")

    extra = []
    if dec.get("baseline_offset") is not None and abs(dec["baseline_offset"]) > BASELINE_TOL:
        extra.append(f"其中 {_fmt(abs(dec['baseline_offset']))}μm 属基准偏移"
                     f"（参照工况本身就偏离标准值），与参数无关，建议先校准模型")

    # 3) 调整建议：优先推荐能达标的，其次最接近的
    cur_of = {r["name"]: r["current"] for r in rows}
    segs = []
    if cf_map:
        reached = [(k, v) for k, v in cf_map.items() if v.get("reached")]
        if reached:
            reached.sort(key=lambda kv: -abs(kv[1]["delta"]))
            items = [f"{_label(k)} 由 {_fmt(cur_of[k])} 调至 {_fmt(v['suggested'])}"
                     f"（预期粒径 {_fmt(v['expected_size'])}μm）" for k, v in reached[:2]]
            segs.append("调整后可达标：" + "、".join(items))
        else:
            best_k, best_v = min(cf_map.items(), key=lambda kv: abs(kv[1].get("gap", 99)))
            segs.append(f"单参数均无法完全达标，最优选择是将 {_label(best_k)} "
                        f"由 {_fmt(cur_of[best_k])} 调至 {_fmt(best_v['suggested'])}"
                        f"（粒径可回升至 {_fmt(best_v['expected_size'])}μm，仍差 "
                        f"{_fmt(abs(best_v.get('gap', 0)))}μm），建议多参数协同寻优")

    non_ctrl = [r["label_zh"] for r in picked if not r["controllable"]]
    if non_ctrl:
        segs.append(f"另外，{'、'.join(non_ctrl)}属物料/上游参数，需协调上游控制")
    if not segs:
        segs.append("主要责任参数的调整空间有限，建议改用多参数寻优（/optsearch）")

    text = head + "。" + summary
    if extra:
        text += "（" + "，".join(extra) + "）"
    text += "。" + "；".join(segs) + "。"
    return text


# ============================================================
# 对外入口
# ============================================================
def analyze(model_id, features, target_size, observed_size=None,
            reference=None, top_k=DEFAULT_TOP_K, ig_steps=64,
            dataset_id=None, sensitivity_pct=SENSITIVITY_PCT):
    """
    目标偏差归因（积分梯度 + 灵敏度）

    model_id       : 模型 ID
    features       : {英文key: 值}，需包含全部模型特征
    target_size    : 标准粒径（μm）
    observed_size  : 实测粒径（可选）
    reference      : "auto" | {"values": {...}} | {"product": "..."}
    top_k          : 返回责任最大的前 K 个参数，默认 5
    dataset_id     : 构造参照点与共线检测用的数据集，默认最新
    sensitivity_pct: 灵敏度扰动幅度（%），默认 ±5%
    """
    m = _Model(model_id)

    missing = [k for k in m.keys if k not in features]
    if missing:
        raise ValueError(f"missing model feature: {missing}")

    x = np.array([float(features[k]) for k in m.keys], dtype=float)
    x_ref, ref_info, ref_warn = _build_reference(m, reference, dataset_id)

    y_hat = m.predict_one(x)
    y_hat_ref = m.predict_one(x_ref)

    target = float(target_size)
    observed = float(observed_size) if observed_size is not None else None
    param_attr = y_hat - y_hat_ref
    base_offset = y_hat_ref - target
    model_err = (observed - y_hat) if observed is not None else None
    # 总偏差口径：有实测值时以实测为准，保证三项之和严格等于 total_deviation
    total_dev = (observed - target) if observed is not None else (y_hat - target)

    # ---- 归因 ----
    ig = _ig(m, x, x_ref, ig_steps)
    groups, group_info = _collinear_groups(m, dataset_id)
    group_of = {}
    for gi, idxs in enumerate(groups):
        for i in idxs:
            group_of[i] = gi

    # ---- 灵敏度 ----
    sens = _sensitivity(m, x, sensitivity_pct)

    # ---- 贡献明细 ----
    abs_ig = np.abs(ig)
    denom = abs_ig.sum()
    rows = []
    for i, k in enumerate(m.keys):
        rows.append({
            "name": k,
            "label_zh": _label(k),
            "current": round(float(x[i]), 4),
            "reference": round(float(x_ref[i]), 4),
            "deviation": round(float(x[i] - x_ref[i]), 4),
            "contribution_um": round(float(ig[i]), 4),
            "share": round(float(abs_ig[i] / denom), 4) if denom > 0 else 0.0,
            "direction": "increase" if ig[i] > 0 else ("decrease" if ig[i] < 0 else "none"),
            "controllable": k in CONTROLLABLE_KEYS,
            "sensitivity_size_pct": sens[k]["size_pct"],
            "sensitivity_energy_pct": sens[k]["energy_pct"],
            "collinear_group": "+".join(m.keys[j] for j in groups[group_of[i]])
                               if len(groups[group_of[i]]) > 1 else None,
        })
    rows.sort(key=lambda r: -abs(r["contribution_um"]))

    # ---- 反事实：只对进入榜单的参数求解，可调优先 ----
    cf_map = {}
    for r in rows[:max(top_k, 5)]:
        if not r["controllable"]:
            continue
        res = _counterfactual_one(m, x, m.keys.index(r["name"]), target)
        if res:
            cf_map[r["name"]] = res

    for r in rows:
        cf = cf_map.get(r["name"])
        if cf:
            r["suggested"] = cf["suggested"]
            r["delta"] = cf["delta"]
            r["expected_size"] = cf["expected_size"]
            r["reached"] = cf.get("reached", False)

    top_rows = rows[:int(top_k)]

    # ---- 告警 ----
    warnings = []
    if ref_warn:
        warnings.append({"code": "REFERENCE_FALLBACK", "msg": ref_warn})
    if abs(base_offset) > BASELINE_TOL:
        warnings.append({
            "code": "BASELINE_OFFSET_EXCEEDS_TOL",
            "value": round(float(base_offset), 4),
            "msg": f"参照工况本身偏离标准 {base_offset:+.2f}μm，"
                   f"建议先校准模型，否则参数归因占比会被稀释",
        })
    if not cf_map:
        warnings.append({
            "code": "NO_FEASIBLE_SINGLE_PARAM",
            "msg": "可调参数在训练区间内均无法单参数达标，建议改用多参数寻优（/optsearch）",
        })

    # ---- 共线组（只保留真正的多成员组）----
    collinear = []
    for idxs in groups:
        if len(idxs) < 2:
            continue
        members = [m.keys[i] for i in idxs]
        collinear.append({
            "group": "+".join(members),
            "members": members,
            "contribution_um": round(float(sum(ig[i] for i in idxs)), 4),
            "note": "组内参数高度共线，数学上无法区分，请按组解读",
        })

    conclusion = _build_conclusion(top_rows, target, y_hat, observed, total_dev,
                                   {"model_error": model_err,
                                    "parameter_attributable": param_attr,
                                    "baseline_offset": base_offset},
                                   cf_map)

    # ---- 完备性校验 ----
    completeness = {
        "sum_contribution": round(float(ig.sum()), 6),
        "parameter_attributable": round(float(param_attr), 6),
        "abs_error": float(abs(ig.sum() - param_attr)),
    }

    result = {
        "model_id": model_id,
        "target_size": round(target, 4),
        "predicted_size": round(float(y_hat), 4),
        "observed_size": round(observed, 4) if observed is not None else None,
        "total_deviation": round(float(total_dev), 4),
        "deviation_basis": "observed" if observed is not None else "predicted",
        "decomposition": {
            "model_error": round(float(model_err), 4) if model_err is not None else None,
            "parameter_attributable": round(float(param_attr), 4),
            "baseline_offset": round(float(base_offset), 4),
        },
        "reference": {
            **ref_info,
            "predicted": round(float(y_hat_ref), 4),
        },
        "top_parameters": top_rows,
        "collinear_groups": collinear,
        "conclusion": conclusion,
        "completeness": completeness,
        "warnings": warnings,
    }

    log.info("归因完成 | model=%s target=%.2f 预测=%.4f 实测=%s | 总偏差=%+.4f(%s) "
             "可归因=%+.4f 基准偏移=%+.4f | Top1=%s(%.4f)",
             model_id, target, y_hat, observed, total_dev,
             "observed" if observed is not None else "predicted",
             param_attr, base_offset,
             top_rows[0]["name"] if top_rows else "-",
             top_rows[0]["contribution_um"] if top_rows else 0.0)
    return result
