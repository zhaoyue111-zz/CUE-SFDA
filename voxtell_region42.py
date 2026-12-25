"""VoxTell C0 区域选择实验的 CPU 参考函数（NumPy、SciPy）。

输入为单例原生滑窗融合后已去 padding、对齐的 3D ROI。
早期 EE、晚期 LL 是 logits。复核视图是前景概率。训练和推理不读取标签。
仅在封存输出后的验证进程调用 audit_ceiling，不返回最优动作。
运行 python voxtell_region42.py --self-test 检查计数和上界。
"""
import sys
from itertools import product

import numpy as np
from scipy import ndimage as ndi


def _volume(x, shape=None):
    x = np.asarray(x)
    if x.ndim != 3 or not x.size or (shape is not None and x.shape != shape):
        raise ValueError("Expected nonempty, aligned D/H/W arrays")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite volume")
    return x


def regions(ee, ll):
    """Low 分支。id=0 是不变区域。direction=+1 表示换回 E 会增加前景。"""
    ee = _volume(ee)
    ll = _volume(ll, ee.shape)
    early, late = ee >= 0, ll >= 0
    # Only label after the global sliding-window fusion. Opposite signs never merge.
    conn = ndi.generate_binary_structure(3, 1)
    ids, nadd = ndi.label(early & ~late, structure=conn)
    remove, ndrop = ndi.label(late & ~early, structure=conn)
    mask = remove > 0
    ids[mask] = remove[mask] + nadd
    direction = np.r_[np.ones(nadd), -np.ones(ndrop)].astype(np.int64)
    return ids, direction


def _stats(ids, direction, late):
    ids = np.asarray(ids)
    direction = np.asarray(direction)
    n = len(direction)
    if ids.shape != late.shape or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() > n:
        raise ValueError("Invalid region IDs")
    if direction.shape != (n,) or not np.all(np.isin(direction, [-1, 1])):
        raise ValueError("Invalid direction")
    size = np.bincount(ids.ravel(), minlength=n+1)[1:]
    late_fg = np.bincount(ids[late], minlength=n+1)[1:]
    if np.any(size == 0) or not np.array_equal(late_fg, np.where(direction < 0, size, 0)):
        raise ValueError("Region does not match late prediction")
    return size * direction


def _sum_per_region(ids, q, n):
    # Work slice by slice to limit the peak cost of converting float32 weights to float64.
    out = np.zeros(n + 1, dtype=np.float64)
    for idx, value in zip(ids, q):
        out += np.bincount(idx.ravel(), weights=value.ravel(), minlength=n+1)
    return out[1:]


def soft_targets(ll, ids, direction, views):
    """views 为等权、已对齐的复核概率迭代器，不能传标签。

    输出均按 region_id-1 索引。delta 为逐区单独切换的平均软 Dice 变化。
    同例权重在外层按有效权重和归一化。所有变化均为零则跳过此例。
    """
    late = _volume(ll) >= 0
    dv = _stats(ids, direction, late)
    count = len(dv)
    signed = np.zeros(count, dtype=np.float64)
    mass = np.zeros_like(signed)
    n = 0
    for q in views:
        q = _volume(q, late.shape)
        if q.min() < 0 or q.max() > 1:
            raise ValueError("Expected probabilities")
        den = int(late.sum()) + q.sum(dtype=np.float64)
        if den == 0:
            # No positive mass in either mask. No useful advice.
            continue
        tp = np.sum(q, where=late, dtype=np.float64)
        dt = _sum_per_region(ids, q, count) * direction
        # Linear-denominator soft Dice. A null reference gives no signal.
        post = np.divide(2 * (tp + dt), den + dv, out=np.zeros_like(signed), where=den + dv > 0)
        diff = post - 2 * tp / den
        signed += diff
        mass += np.abs(diff)
        n += 1
    if not n:
        raise ValueError("No usable held-out views")
    ratio = np.divide(signed, mass, out=np.zeros_like(signed), where=mass > 0)
    return dict(target=np.clip(0.5 * (1 + ratio), 0, 1),
                weight=np.abs(signed) / n, delta=signed / n)


def select_low(ee, ll, ids, scores):
    """scores 是每区的预测 logit，或无训练对照中的 delta。平局保持 LL。"""
    ee = _volume(ee)
    ll = _volume(ll, ee.shape)
    scores = np.asarray(scores)
    if ids.shape != ll.shape or ids.dtype.kind not in "iu" or ids.min() < 0:
        raise ValueError("Invalid region IDs")
    if scores.shape != (int(ids.max()),) or not np.isfinite(scores).all():
        raise ValueError("One finite score per region required")
    if not np.array_equal(ids != 0, (ee >= 0) != (ll >= 0)):
        raise ValueError("Mismatch between candidates and inputs")
    return np.where(np.r_[False, scores > 0][ids], ee, ll)


def audit_ceiling(ee, ll, gt, *, high):
    """验证专用。精确计算每个分歧区二选一可达到的 Dice 上界。

    High 固定 EE。假定本任务 GT 非空，空 GT 明确报错以免沿用另一种计分协议。
    使用整数比较最大化分式，不枚举所有动作，不允许把标签选择返回训练。
    """
    ee = _volume(ee)
    ll = _volume(ll, ee.shape)
    gt = _volume(gt, ll.shape)
    if not np.isin(gt, [0, 1]).all() or not gt.any():
        raise ValueError("Validation44 expects a nonempty binary tumor mask")
    gt = gt.astype(bool, copy=False)
    late = (ee if high else ll) >= 0
    t = int((late & gt).sum())
    d = int(late.sum()) + int(gt.sum())
    if high:
        return 2.0 * t / d
    ids, direction = regions(ee, ll)
    dv = _stats(ids, direction, late)
    dt = np.bincount(ids[gt], minlength=len(dv)+1)[1:] * direction
    # At ratio u/v the maximizer of TP*v - u*(predicted + GT) is separable.
    # Keep the baseline for neutral choices. Strict improvement avoids cycles.
    u, v = t, d
    while True:
        choice = dt * v > dv * u
        un = t + int(dt[choice].sum())
        vn = d + int(dv[choice].sum())
        if un * v <= u * vn:
            return 2.0 * u / v
        u, v = un, vn


def _test():
    rng = np.random.default_rng(42)
    for i in range(120):
        shape = (2, 2, 2)
        ee, ll = rng.normal(size=(2, *shape))
        if i == 0:
            ee = ll.copy()
        if i == 1:
            ee[:] = 0
            ll[:] = -1
        if i == 2:
            ee[:] = -1
            ll[:] = 0
        gt = rng.random(shape) > 0.65
        gt[0, 0, 0] = True
        ids, direction = regions(ee, ll)
        late = ll >= 0
        n = len(direction)
        assert np.array_equal(select_low(ee, ll, ids, np.zeros(n)), ll)
        assert np.array_equal(select_low(ee, ll, ids, np.ones(n)) >= 0, ee >= 0)

        def dice(x, y):
            return 2 * (x*y).sum() / (x.sum()+y.sum())

        refs = rng.random((4, *shape))
        labels = soft_targets(ll, ids, direction, refs)
        for j in range(n):
            flips = late ^ (ids == j+1)
            delta = np.array([dice(flips,q)-dice(late,q) for q in refs])
            assert np.isclose(labels["delta"][j], delta.mean())
            assert np.isclose(labels["target"][j], delta.clip(min=0).sum()/np.abs(delta).sum())
        optimum = max(dice(select_low(ee, ll, ids, action) >= 0, gt)
                      for action in product([0,1], repeat=n))
        assert np.isclose(audit_ceiling(ee, ll, gt, high=False), optimum)
        assert np.isclose(audit_ceiling(ee, ll, gt, high=True), dice(ee>=0,gt))
    print("120 synthetic cases passed: mask selection, soft gains, exhaustive Dice ceilings")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("Import this module in the project or run with --self-test")
    _test()
