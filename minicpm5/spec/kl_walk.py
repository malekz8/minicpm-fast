"""Sparse speculative-sampling walk with exact (KL=0) and KKT KL-optimal emitted distribution.

Ported cleanly from bonsai-fast/bonsai/spec/kl_walk.py.
Given filtered target p_i (top-k/top-p) and drafter q_i on sparse supports, picks emitted
distribution r_i and runs exact speculative sampling of q_i against r_i:
  - mode="exact": r = p (KL == 0, strictly lossless)
  - mode="opt":   r = argmax_r sum_x min(q(x), r(x)) - mu * KL(p || r), KKT solution
                  r(x) = clip(q(x), mu * p(x) / nu, mu * p(x) / (nu - 1)).
"""
from __future__ import annotations

import math
import numpy as np


def union(p_ids, p_w, q_ids, q_w):
    """Merge sparse [n, k] target and [n, kq] drafter supports without double counting."""
    m = q_ids[:, :, None] == p_ids[:, None, :]
    m &= p_w[:, None, :] > 0
    q_on_p = np.einsum("nq,nqk->nk", q_w, m.astype(np.float64))
    q_off = np.where(m.any(2), 0.0, q_w)
    ids = np.concatenate([p_ids, q_ids], 1)
    p = np.concatenate([p_w, np.zeros_like(q_w)], 1)
    q = np.concatenate([q_on_p, q_off], 1)
    return ids, p, q


def target_opt(p, q, mu, iters: int = 48):
    """KKT-optimal emitted distribution r for all rows at once (p, q: [n, U] float64)."""
    on = p > 0
    mp = mu * p
    lo = np.full(p.shape[0], 1e-9)
    hi = np.full(p.shape[0], 1e12)

    def r_of(nu):
        nu = nu[:, None]
        a = mp / nu
        b = np.where(nu > 1.0, mp / np.maximum(nu - 1.0, 1e-300), np.where(on, np.inf, 0.0))
        return np.where(on, np.minimum(np.maximum(q, a), b), 0.0)

    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        big = r_of(mid).sum(1) > 1.0
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    r = r_of(np.sqrt(lo * hi))
    return r / r.sum(1, keepdims=True)


def kl_rows(p, r):
    on = p > 0
    return np.where(on, p * (np.log(np.where(on, p, 1.0)) - np.log(np.maximum(r, 1e-300))), 0.0).sum(1)


def _target_opt_row(p_on: list[float], q_on: list[float], mu: float) -> list[float]:
    """Exact 2-branch scalar KKT solver for one sparse row (<= 20 active tokens, zero NumPy dispatch)."""
    mp = [mu * p for p in p_on]
    s1 = sum(q if q > m else m for q, m in zip(q_on, mp))
    if s1 <= 1.0:
        lo, hi = mu * 0.999999, 1.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            inv = 1.0 / mid
            s = sum(q if q > m * inv else m * inv for q, m in zip(q_on, mp))
            if s > 1.0:
                lo = mid
            else:
                hi = mid
        inv = 2.0 / (lo + hi)
        r_on = [q if q > m * inv else m * inv for q, m in zip(q_on, mp)]
    else:
        sqrt = math.sqrt
        lo_d, hi_d = 1e-15, (mu * 1.000001 if mu > 1e-6 else 1e-6)
        for _ in range(28):
            dd = sqrt(lo_d * hi_d)
            ia = 1.0 / (1.0 + dd)
            ib = 1.0 / dd
            s = 0.0
            for q, m in zip(q_on, mp):
                a = m * ia
                b = m * ib
                v = q if q > a else a
                s += v if v < b else b
            if s > 1.0:
                lo_d = dd
            else:
                hi_d = dd
        dd = sqrt(lo_d * hi_d)
        ia = 1.0 / (1.0 + dd)
        ib = 1.0 / dd
        r_on = []
        for q, m in zip(q_on, mp):
            a = m * ia
            b = m * ib
            v = q if q > a else a
            r_on.append(v if v < b else b)
    inv_sum = 1.0 / sum(r_on)
    return [v * inv_sum for v in r_on]


def walk(rng, p_ids, p_w, q_ids, q_w, d, mode: str = "exact", mu=None, want_kl: bool = False):
    """Run lazy row-by-row speculative walk (stops immediately on first rejection).

    Args:
      rng: numpy Generator or random.Random (must implement `.random()`)
      p_ids, p_w: [n+1, k] target sparse ids and probs (positions 0..n-1 verify drafts, n is bonus)
      q_ids, q_w: [n, kq] drafter sparse ids and probs
      d: [n] drafted token IDs
      mode: "exact" (KL == 0) or "opt" (KKT r balancing acceptance vs mu * KL(p || r))

    Returns:
      (accepted_count, emitted_tokens, per_row_kl_or_None)
    """
    pi_all = p_ids.tolist() if hasattr(p_ids, "tolist") else p_ids
    pw_all = p_w.tolist() if hasattr(p_w, "tolist") else p_w
    qi_all = q_ids.tolist() if hasattr(q_ids, "tolist") else q_ids
    qw_all = q_w.tolist() if hasattr(q_w, "tolist") else q_w
    d_l = d.tolist() if hasattr(d, "tolist") else d
    n = len(d_l)
    use_opt = mode == "opt" and bool(mu)
    log = math.log
    kls = [] if want_kl else None
    out = []

    for i in range(n):
        pi, pw, qi, qw = pi_all[i], pw_all[i], qi_all[i], qw_all[i]
        p_map: dict[int, float] = {}
        for tid, w in zip(pi, pw):
            if w > 0.0:
                tid_i = int(tid)
                p_map[tid_i] = p_map.get(tid_i, 0.0) + float(w)
        q_on_map: dict[int, float] = {}
        qd_extra = 0.0
        di = int(d_l[i])
        for tid, w in zip(qi, qw):
            if w > 0.0:
                tid_i = int(tid)
                if tid_i in p_map:
                    q_on_map[tid_i] = q_on_map.get(tid_i, 0.0) + float(w)
                elif tid_i == di:
                    qd_extra += float(w)
        ids = list(p_map.keys())
        p_on = [p_map[t] for t in ids]
        q_list = [q_on_map.get(t, 0.0) for t in ids]
        r_on = _target_opt_row(p_on, q_list, float(mu)) if use_opt else p_on
        if want_kl:
            kls.append(
                sum(p * (log(p) - log(r if r > 1e-300 else 1e-300)) for p, r in zip(p_on, r_on))
            )
        rd = 0.0
        qd = qd_extra
        for tid, rv, qv in zip(ids, r_on, q_list):
            if tid == di:
                rd = rv
                qd += qv
                break
        if qd > 0.0 and rng.random() * qd < rd:
            out.append(di)
            continue
        res = [rv - qv if rv > qv else 0.0 for rv, qv in zip(r_on, q_list)]
        rs = sum(res)
        if rs <= 0.0:
            res = r_on
            rs = sum(res)
        u = rng.random() * rs
        c = 0.0
        pick = ids[-1]
        for tid, w in zip(ids, res):
            c += w
            if u < c:
                pick = tid
                break
        out.append(int(pick))
        return i, out, (np.array(kls, dtype=np.float64) if want_kl else None)

    pi_n, pw_n = pi_all[n], pw_all[n]
    u = rng.random() * sum(pw_n)
    c = 0.0
    pick = int(pi_n[-1])
    for tid, w in zip(pi_n, pw_n):
        c += w
        if u < c:
            pick = int(tid)
            break
    out.append(int(pick))
    return n, out, (np.array(kls, dtype=np.float64) if want_kl else None)
