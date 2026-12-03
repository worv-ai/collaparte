"""Right-hand (co-actor) perturbation library — the four families T / D / S / E."""
from __future__ import annotations
import hashlib
from copy import deepcopy
import numpy as np
CATEGORIES = {'clean': ('control', False), 'T_pause': ('T', False), 'T_slowfast': ('T', False), 'T_freeze': ('T', False), 'T_multi': ('T', False), 'D_drift': ('D', False), 'D_offset': ('D', False), 'D_jitter': ('D', False), 'D_tremor': ('D', False), 'S2_misbelief': ('S', False), 'S6_roleswap': ('S', True), 'E1_leave': ('E', True), 'E3_drop': ('E', True)}
COUPLED_ONLY = {'S6_roleswap'}
TAPE_KINDS = ('clean', 'T_pause', 'T_slowfast', 'T_freeze', 'T_multi')

def stable_seed(*key) -> int:
    """Process-independent uint32 seed (python hash() is salted per process)."""
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:4], 'big')

def _as_segments(traj):
    if isinstance(traj, list):
        return deepcopy(traj)

def _ok(seg):
    return seg.get('status', 'Success') == 'Success'

def _flatten(segs):
    return np.concatenate([np.asarray(s['position'], float) for s in segs if _ok(s)], axis=0)

def _flatten_vel(segs):
    """(N,DOF) recorded velocities on the same timeline as `_flatten`, or None when any successful segment lacks a velocity array of its position's shape (v3.9.3)."""
    out = []
    for s in segs:
        if not _ok(s):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): perturb.py:85')
        v = s.get('velocity')
        if v is None or np.shape(v) != np.shape(s['position']):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): perturb.py:88')
        out.append(np.asarray(v, float))
    return np.concatenate(out, axis=0) if out else None

def _rebuild_like(segs, flat, flat_vel=None):
    """Write a flat (N,DOF) array back into the segment structure."""
    (out, i) = (deepcopy(segs), 0)
    ok_segs = [s for s in out if _ok(s)]
    for (k, s) in enumerate(ok_segs):
        n = len(s['position'])
        sl = slice(i, None) if k == len(ok_segs) - 1 else slice(i, i + n)
        s['position'] = flat[sl].copy()
        s['velocity'] = np.asarray(flat_vel[sl], float).copy()
        i += n
    return out

def _event_alpha(n, events, fps=250.0):
    """The per-sample clock rate alpha of `n` source samples under `events` [(s_sec, tau_sec, alpha)] and whether one of them is absorbing (tau = inf with alpha = 0)."""
    alpha = np.ones(n, dtype=float)
    for (s, tau, a) in events:
        i0 = int(np.clip(s * fps, 0, n - 1))
        i1 = n if not np.isfinite(tau) else int(np.clip((s + tau) * fps, 0, n))
        if i1 > i0:
            alpha[i0:i1] = a
    absorbing = any((not np.isfinite(tau) and a == 0.0 for (_, tau, a) in events))
    return (alpha, absorbing)

def _apply_time_events(segs, events, fps=250.0):
    """events."""
    flat = _flatten(segs)
    n = len(flat)
    (alpha, absorbing) = _event_alpha(n, events, fps)
    if not absorbing:
        deficit = n - 1 - float(alpha.sum())
        if deficit > 0:
            cap = int(40 * n)
            extra = int(min(np.ceil(deficit), max(0, cap - n)))
            if extra > 0:
                alpha = np.concatenate([alpha, np.ones(extra, dtype=float)])
    phi = np.cumsum(alpha)
    phi = np.clip(phi, 0, n - 1)
    idx = np.floor(phi).astype(int)
    frac = (phi - idx)[:, None]
    nxt = np.clip(idx + 1, 0, n - 1)
    warped = flat[idx] * (1 - frac) + flat[nxt] * frac
    fvel = _flatten_vel(segs)
    wvel = None
    if fvel is not None:
        rate = np.diff(np.concatenate([[0.0], phi]))[:, None]
        wvel = (fvel[idx] * (1 - frac) + fvel[nxt] * frac) * rate
    return (_rebuild_like(segs, warped, wvel), float(phi[-1] / max(n - 1, 1)), idx)

def sample_time_events(kind, rng, duration_sec):
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): perturb.py:182')
TAPE_POSITION_CHANNELS = ('arm_target', 'grip_target', 'grip_val')
TAPE_VELOCITY_CHANNELS = ('arm_vel', 'grip_vel')

def sample_rows(arr, w):
    """THE interpolation op on a per-physics-step channel (both arms, every channel)."""
    a = np.asarray(arr)
    n = a.shape[0]
    ww = np.clip(np.asarray(w, dtype=float), 0.0, float(n - 1))
    i = np.floor(ww).astype(np.int64)
    f = ww - i
    (ai, aj) = (a[i], a[np.minimum(i + 1, n - 1)])
    fb = f.reshape(f.shape + (1,) * (a.ndim - 1))
    return np.where((fb == 0.0) | (ai == aj), ai, ai * (1.0 - fb) + aj * fb)

def place_events(events, n_right, n_steps):
    """The drawn events [(s, tau, alpha)] placed on the tape clock."""
    return [(float(s) * float(n_steps) / float(n_right), tau, a) for (s, tau, a) in events]

def tape_flags(qf_calls, pos, rate):
    """Per output sample."""
    p = np.asarray(pos, dtype=float)
    fl = np.floor(p)
    qf = np.ones(len(p), dtype=bool) if qf_calls is None else np.asarray(qf_calls)[fl.astype(np.int64)] > 0
    return (qf, (p == fl) & (np.asarray(rate, dtype=float) == 1.0))

def warp_tape(channels, events_placed, fps=250.0, *, cover_events=False):
    """A time warp of one side's drive-state tape (N+1 rows."""
    n = len(channels['arm_target'])
    big_n = n - 1
    horizon = n
    if cover_events:
        horizon = max([n, *(int(np.ceil((start + duration) * fps)) + 1 for (start, duration, _) in events_placed if np.isfinite(duration))])
    (alpha, absorbing) = _event_alpha(horizon, events_placed, fps)
    if not absorbing and big_n > 0:
        cap = max(horizon, int(40 * n))
        cs = np.cumsum(alpha)
        current = len(alpha)
        if current >= 2 and cs[current - 2] < big_n:
            k = max(1, min(int(np.ceil(big_n - cs[current - 1])) + 1, cap - current))
            alpha = np.concatenate([alpha, np.ones(k, dtype=float)])
            cs = np.cumsum(alpha)
            while len(alpha) < cap and cs[len(alpha) - 2] < big_n:
                pass
    phi = np.concatenate([[0.0], np.cumsum(alpha)[:-1]])
    pos = np.minimum(phi, float(big_n))
    rate = np.minimum(phi + alpha, float(big_n + 1)) - np.minimum(phi, float(big_n + 1))
    out = {c: sample_rows(channels[c], pos) for c in TAPE_POSITION_CHANNELS}
    for c in TAPE_VELOCITY_CHANNELS:
        v = sample_rows(channels[c], pos)
        out[c] = v * rate.reshape((-1,) + (1,) * (v.ndim - 1))
    (out['qf'], out['exact']) = tape_flags(channels.get('qf_calls'), pos, rate)
    (out['phi'], out['rate']) = (pos, rate)
    out['phi_end'] = float(pos[-1] / big_n) if big_n > 0 else 1.0
    out['absorbing'] = bool(absorbing)
    return out

def perturb_tape(channels, kind, rng, *, duration_sec, n_right, cover_events=False):
    """The partner's drive-state tape under `kind` -> (channels, meta)."""
    if kind not in TAPE_KINDS:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): perturb.py:312')
    meta = {'kind': kind, 'family': CATEGORIES[kind][0], 'velocity': 'tape'}
    if kind == 'clean':
        return (channels, meta)
    events = sample_time_events(kind, rng, duration_sec)
    big_n = len(channels['arm_target']) - 1
    placed = place_events(events, n_right, big_n)
    wch = warp_tape(channels, placed, cover_events=cover_events)

    def _rounded(evs):
        return [{'s': round(s, 3), 'tau': None if not np.isfinite(t) else round(t, 3), 'alpha': round(a, 3)} for (s, t, a) in evs]
    meta['events'] = _rounded(events)
    meta['events_placed'] = _rounded(placed)
    meta['event_clock_scale'] = round(big_n / float(n_right), 6)
    meta['phi_end'] = round(wch['phi_end'], 3)
    meta['absorbing'] = any((not np.isfinite(t) for (_, t, _) in events))
    return (wch, meta)

def perturb_right(traj, kind, rng, duration_sec=None, other=None, aux=None):
    """Return (segments, meta)."""
    segs = _as_segments(traj)
    meta = {'kind': kind, 'family': CATEGORIES[kind][0]}
    meta['velocity'] = 'recorded' if isinstance(traj, list) and _flatten_vel(segs) is not None else 'none'
    if kind == 'clean':
        return (segs, meta)
    if kind.startswith('T_'):
        dur = duration_sec if duration_sec else len(_flatten(segs)) / 250.0
        events = sample_time_events(kind, rng, dur)
        (segs, phi_end, idx_map) = _apply_time_events(segs, events)
        if aux is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): perturb.py:409')
        meta['events'] = [{'s': round(s, 3), 'tau': None if not np.isfinite(t) else round(t, 3), 'alpha': round(a, 3)} for (s, t, a) in events]
        meta['phi_end'] = round(phi_end, 3)
        meta['absorbing'] = any((not np.isfinite(t) for (_, t, _) in events))
        return (segs, meta)

def tree_digest(obj) -> str:
    """sha256 of a canonical encoding of a nested structure (dicts in insertion order, tuples and lists distinguished, arrays by dtype / shape / bytes, scalars by type and repr)."""
    import json

    def enc(o):
        if isinstance(o, dict):
            return ['d', [[str(k), enc(v)] for (k, v) in o.items()]]
        if isinstance(o, list):
            return ['l', [enc(v) for v in o]]
        if isinstance(o, tuple):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): perturb.py:461')
        if isinstance(o, np.ndarray):
            a = np.ascontiguousarray(o)
            return ['a', a.dtype.str, list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]
        if o is None:
            return ['n']
        if isinstance(o, (bool, np.bool_)):
            return ['b', type(o).__name__, bool(o)]
        if isinstance(o, (int, np.integer)):
            return ['i', type(o).__name__, int(o)]
        if isinstance(o, (float, np.floating)):
            return ['f', type(o).__name__, repr(float(o))]
        if isinstance(o, str):
            return ['s', o]
    return hashlib.sha256(json.dumps(enc(obj)).encode()).hexdigest()
_PINNED_PERTURB_RIGHT = {'2': {'clean': ('6f18579199b39af685ac45bf76323c28ab7ef2f6f7244f3528d72ef880940a6b', 80126243588472481128387010853948938893), 'T_pause': ('b21527cb74b80dd1f3c5992d155709933b0e0baf2a353ded84188aa20f5f5a5a', 68997804557280349268843359141168972691), 'T_slowfast': ('d3247c44e58e753eb706057a636ab67da75b6fe3c916a077e79d07503b048823', 96990492314466875254837851351752160944), 'T_freeze': ('16ab3a31922b614eb253ae09559725f6d6d5d6d2d6e29ceba6dfbf6a66b6431f', 150928070731529965384072524150863002372), 'T_multi': ('01ddf3dc80884f98c5528a58835deb7aedd5c6ac92244fe5f0d9f2aaa5900007', 73452842558537851029770032318728868038), 'D_drift': ('7cab340aa5f51da9d273df940fa358a818018d0afabe88c1f96e2c0d55c6b800', 318148472406082359312513687783958721496), 'D_jitter': ('a734604e3752afaeca36c05e831e63ba0066b255949042ef9c16fcfbae4e1e02', 317576691205482680448853257684045347162), 'S2_misbelief': ('a4a85d5a42b4de17d0894297cef09631894826697dbfe4a80fef15c75791a047', 129157792442719429220446012824232506939), 'E1_leave': ('7f47164e4c1d724703c47509b3e4918b21fa69202174a8648b73cd6f527c0ab0', 315604500519376158668953323194934323697)}, '1': {'clean': ('144597d34dec55d24049a2eea513bc5063aef697a899c2ec45972e40146145e0', 80126243588472481128387010853948938893), 'T_pause': ('a20e678cda4dc54676f83ccd875c572ff4835a2d52d4c473d2bc52eb71d5c895', 68997804557280349268843359141168972691), 'T_slowfast': ('48ad2ba4ef9d993db616edec17cbfec216fa5a33994ca30b959cf60ef8254907', 96990492314466875254837851351752160944), 'T_freeze': ('6f493405c8c8c4e1cf9803bf17108cfc0c7e2f51a3351621ef73f640584820cb', 150928070731529965384072524150863002372), 'T_multi': ('e76254c65c2b078665c92dd209182e4140b5f5e7134f3aa5810a9c10b23b6ae9', 73452842558537851029770032318728868038), 'D_drift': ('f057e143ba789249fd9aca838f4b2c1376cb92d3c97afa3b93907470c8dec966', 318148472406082359312513687783958721496), 'D_jitter': ('0e981881025dfb2f8961a460775dea60d2d02dea5ef29ad6c5300d85fa161938', 317576691205482680448853257684045347162), 'S2_misbelief': ('d81742a434ccd65e962b7032a085c37dbfe60e9785bf28cf129684f544c46e15', 129157792442719429220446012824232506939), 'E1_leave': ('1db8ef96ece89f4499e57c6a03ab4607c5f7c093b0348294f1dfd7d219b5653e', 315604500519376158668953323194934323697)}}
_PINNED_APPLY = {'2': 'e89421344bcf9b43bb907f2605667b972e82f39030a00faf694866eb6cf3d874', '1': 'bcd42d3e3c9be835971a5cbbfd1076c4b03ed003fd85cab92f1a80c016432334'}
_PINNED_APPLY_TRANSIENT = {'2': 'a67f9c89f300a363bd6ef54bdcac6830d91d25ed30d5fef3103da5d7352956b2', '1': '1f877dbb848ad1a162bd00bcd3c731cecaa7dad652ebe3da4e4aa6aec31cca5a'}
if __name__ == '__main__':
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): perturb.py:738')
