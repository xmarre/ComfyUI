"""Run one thread block of a compiled CUDA kernel from its PTX, on the CPU.

This checks kernels that use inline PTX when no GPU is available. It covers the
instructions that the ConvRot quantizer kernels use and raises on any other.
It also reports shared-memory accesses by different threads that no barrier
orders. rcp.approx and rsqrt.approx are evaluated with correct rounding, so a
GPU can differ by one unit in the last place of these two results. ptxas and the
hardware are outside this check.
"""
import re

import numpy as np

STATIC, DYNAMIC = 0, 1024
WIDTH = {"b8": 1, "u8": 1, "s8": 1, "b16": 2, "u16": 2, "s16": 2, "f16": 2, "bf16": 2, "pred": 1}


def _split(text):
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
            continue
        depth += (ch in "{[(") - (ch in "}])")
        cur += ch
    return [*parts, cur.strip()] if cur.strip() else parts


def _type_width(name):
    if name in WIDTH:
        return WIDTH[name]
    return 8 if name.endswith("64") or name == "f32x2" else 4


def parse(ptx, pattern):
    ptx = re.sub(r"//.*", "", ptx)
    entries = [m for m in re.finditer(r"\.entry\s+(\S+?)\(", ptx) if re.search(pattern, m.group(1))]
    assert len(entries) == 1, [m.group(1) for m in entries]
    name = entries[0].group(1)
    head_end = ptx.index("{", ptx.index(")\n", entries[0].end()))
    params = re.findall(rf"({re.escape(name)}_param_\d+)", ptx[entries[0].end():head_end])
    code, labels, shared, scopes, offset, pos, n_scope = [], {}, {}, [], STATIC, head_end, 0
    for m in re.finditer(r"\.extern\s+\.shared[^;]*?(\S+)\[\];", ptx):
        shared[m.group(1)] = DYNAMIC

    def resolve(token):
        for scope in reversed(scopes):
            if token in scope:
                return scope[token]
        return token

    while True:
        while ptx[pos].isspace():
            pos += 1
        if ptx[pos] == "{":
            scopes.append({})
            n_scope += 1
            # Labels may be used before their definition in this scope.
            depth, end = 0, pos
            while True:
                depth += (ptx[end] == "{") - (ptx[end] == "}")
                end += 1
                if depth == 0:
                    break
            for label in re.findall(r"(?:^|[;{}\n])\s*([$\w]+):\s", ptx[pos:end]):
                scopes[-1][label] = f"{label}@{n_scope}"
            pos += 1
            continue
        if ptx[pos] == "}":
            scopes.pop()
            pos += 1
            if not scopes:
                return code, labels, shared, params
            continue
        label = re.match(r"([$\w]+):\s", ptx[pos:])
        if label:
            labels[resolve(label.group(1))] = len(code)
            pos += label.end()
            continue
        end = ptx.index(";", pos)
        text = " ".join(ptx[pos:end].split())
        pos = end + 1
        if text.startswith(".reg"):
            if "<" not in text:
                for reg in text.split(None, 2)[2].split(","):
                    scopes[-1][reg.strip()] = f"{reg.strip()}@{n_scope}"
            continue
        if text.startswith(".shared"):
            align, width, var, count = re.match(r"\.shared \.align (\d+) \.(\w+) (\S+?)(?:\[(\d+)\])?$", text).groups()
            offset = -(-offset // int(align)) * int(align)
            shared[var] = offset
            offset += _type_width(width) * int(count or 1)
            continue
        guard = re.match(r"@(!?)([%\w]+)\s+", text)
        if guard:
            text = text[guard.end():]
            guard = (bool(guard.group(1)), resolve(guard.group(2)))
        op, _, args = text.partition(" ")
        args = re.sub(r"[%$\w]+", lambda m: resolve(m.group(0)), args)
        code.append((guard, op, _split(args)))


class Block:
    def __init__(self, ptx, pattern, threads, args, memory, shared_bytes, block=(0, 0, 0)):
        self.code, self.labels, self.shared_vars, names = parse(ptx, pattern)
        self.params = dict(zip(names, args, strict=True))
        self.n, self.mem, self.ctaid = threads, memory, block
        self.smem = np.zeros(DYNAMIC + shared_bytes, np.uint8)
        self.regs, self.races = {}, []
        words = len(self.smem) // 4
        self.write = np.full((words, 2), -1, np.int64)
        self.reads = np.full((words, threads), -1, np.int64)
        self.epoch, self.warp_epoch = 0, np.zeros(threads, np.int64)
        self.executed = 0

    # Registers hold raw bits.
    def get(self, a, t="u64"):
        n = self.n
        if a.startswith("{"):
            parts = [self.get(p, "u32") for p in _split(a[1:-1])]
            assert len(parts) == 2
            bits = 16 if t.endswith("32") else 32
            return (parts[0] & ((1 << bits) - 1)) | (parts[1] << np.uint64(bits))
        if a.startswith("%tid.x"):
            v = np.arange(n, dtype=np.uint64)
        elif a.startswith("%ctaid.x"):
            v = np.full(n, self.ctaid[0], np.uint64)
        elif a.startswith("%ntid.x"):
            v = np.full(n, self.n, np.uint64)
        elif a in self.regs:
            v = self.regs[a]
        elif a in self.params:
            v = np.full(n, list(self.params).index(a), np.uint64)
        elif a in self.shared_vars:
            v = np.full(n, self.shared_vars[a], np.uint64)
        elif a.startswith("0f"):
            v = np.full(n, int(a[2:], 16), np.uint64)
        elif a.startswith("0d"):
            v = np.full(n, int(a[2:], 16), np.uint64)
        elif re.fullmatch(r"-?(0x[0-9a-fA-F]+|\d+)U?", a):
            v = np.full(n, int(a.rstrip("U"), 0) & (2**64 - 1), np.uint64)
        else:
            raise KeyError(a)
        w = _type_width(t)
        return v if w == 8 else v & np.uint64((1 << (8 * w)) - 1)

    def put(self, a, v, mask):
        if a == "_":
            return
        old = self.regs.get(a)
        v = np.broadcast_to(np.asarray(v).astype(np.uint64), (self.n,))
        self.regs[a] = np.where(mask, v, old if old is not None else np.uint64(0))

    def f(self, a, ftz=False):
        v = self.get(a, "f32").astype(np.uint32).view(np.float32)
        return _ftz(v) if ftz else v

    def signed(self, a, t):
        w = _type_width(t)
        return self.get(a, t).astype(f"u{w}").view(f"i{w}").astype(np.int64)

    def pred(self, a):
        return self.regs[a.lstrip("!")].astype(bool) ^ a.startswith("!")

    def address(self, a):
        inner = a.strip()[1:-1]
        base, _, off = inner.partition("+")
        if base in self.params:
            return base, int(off or 0)
        return self.get(base.strip()).astype(np.int64) + int(off or 0)

    def track(self, addr, width, mask, store, pc):
        for t in np.flatnonzero(mask):
            for word in range(addr[t] // 4, (addr[t] + width - 1) // 4 + 1):
                writer, when = self.write[word]
                now = self.epoch * 1000 + self.warp_epoch[t]
                def ordered(other, stamp):
                    return other == t or stamp // 1000 != self.epoch or (other // 32 == t // 32 and stamp != now)
                if writer >= 0 and not ordered(writer, when):
                    self.races.append((pc, word, int(writer), int(t)))
                if store:
                    for r in np.flatnonzero(self.reads[word] // 1000 == self.epoch):
                        if not ordered(r, self.reads[word, r]):
                            self.races.append((pc, word, int(r), int(t)))
                    self.write[word] = t, now
                else:
                    self.reads[word, t] = now

    def run(self):
        n = self.n
        pc, waiting, warp_waiting = np.zeros(n, np.int64), np.zeros(n, bool), np.zeros(n, bool)
        done = np.zeros(n, bool)
        while not done.all():
            live = ~(waiting | warp_waiting | done)
            if not live.any():
                assert not warp_waiting.any() and waiting[~done].all(), "deadlock"
                waiting[:] = False
                self.epoch += 1
                self.warp_epoch[:] = 0
                continue
            here = pc[live].min()
            mask = live & (pc == here)
            guard, op, args = self.code[here]
            pc[mask] = here + 1
            self.executed += 1
            if guard:
                mask = mask & (self.regs[guard[1]].astype(bool) ^ guard[0])
                if not mask.any():
                    continue
            if op.startswith("bra"):
                pc[mask] = self.labels[args[0]]
            elif op == "ret":
                done |= mask
            elif op == "bar.sync":
                waiting |= mask
            elif op == "bar.warp.sync":
                warp_waiting |= mask
                for w in range(0, n, 32):
                    if warp_waiting[w:w + 32].all():
                        warp_waiting[w:w + 32] = False
                        self.warp_epoch[w:w + 32] += 1
            else:
                self.step(op, args, mask, int(here))
        return self

    def step(self, op, args, mask, pc):
        parts = op.split(".")
        kind, t = parts[0], parts[-1]
        ftz = "ftz" in parts
        d = args[0] if args else None
        g, f, put = self.get, self.f, self.put

        def putf(v):
            v = np.asarray(v, np.float32)
            put(d, (_ftz(v) if ftz else v).view(np.uint32), mask)

        if kind in ("ld", "st") and parts[1] in ("shared", "global", "param"):
            count = int(parts[2][1:]) if parts[2] in ("v2", "v4") else 1
            width = _type_width(t)
            ref, regs = (args[1], d) if kind == "ld" else (d, args[1])
            regs = _split(regs[1:-1]) if regs.startswith("{") else [regs]
            assert len(regs) == count
            addr = self.address(ref)
            if parts[1] == "param":
                raw = self.params[addr[0]]
                raw = raw if isinstance(raw, bytes) else int(raw).to_bytes(8, "little", signed=raw < 0)
                for i, r in enumerate(regs):
                    put(r, int.from_bytes(raw[addr[1] + i * width:addr[1] + (i + 1) * width], "little"), mask)
                return
            mem = self.smem if parts[1] == "shared" else self.mem
            assert (addr[mask] % (count * width) == 0).all(), (op, "alignment")
            assert ((addr[mask] >= 0) & (addr[mask] + count * width <= len(mem))).all(), (op, pc, "bounds")
            if parts[1] == "shared":
                self.track(addr, count * width, mask, kind == "st", pc)
            for i, r in enumerate(regs):
                index = (np.where(mask, addr, 0) + i * width)[:, None] + np.arange(width)
                if kind == "ld":
                    value = np.zeros((self.n, 8), np.uint8)
                    value[:, :width] = mem[index]
                    put(r, value.view(np.uint64)[:, 0], mask)
                else:
                    mem[index[mask]] = g(r).view(np.uint8).reshape(-1, 8)[mask, :width]
        elif kind == "cvta":
            put(d, g(args[1]), mask)
        elif op.startswith(("mbarrier.init", "mbarrier.arrive", "fence", "cp.async.commit", "cp.async.wait")):
            pass
        elif op.startswith("mbarrier.try_wait"):
            put(d, 1, mask)
        elif op.startswith("cp.async.bulk.tensor.3d.shared"):
            handle, coords = _split(args[1][1:-1])
            for i in np.flatnonzero(mask):
                tensor = list(self.params.values())[int(g(handle)[i])]
                x, y, row = (int(g(c)[i]) for c in _split(coords[1:-1]))
                assert (x, y) == (0, 0)
                self.tma(tensor, row, int(self.address(d)[i]))
        elif op == "cp.async.cg.shared.global":
            dst, src = self.address(d), self.address(args[1])
            size = g(args[3], "u32") if len(args) > 3 else np.full(self.n, 16, np.uint64)
            assert args[2] == "16" and (dst[mask] % 16 == 0).all()
            self.track(dst, 16, mask, True, pc)
            for i in np.flatnonzero(mask):
                row = np.zeros(16, np.uint8)
                row[:int(size[i])] = self.mem[src[i]:src[i] + int(size[i])]
                self.smem[dst[i]:dst[i] + 16] = row
        elif kind == "mov":
            if d.startswith("{"):
                low, high = _split(d[1:-1])
                bits = 4 * _type_width(t)
                v = g(args[1], t)
                put(low, v & np.uint64((1 << bits) - 1), mask)
                put(high, v >> np.uint64(bits), mask)
            else:
                put(d, g(args[1], t), mask)
        elif t == "f32x2":
            a, b = ([_ftz((g(x) >> np.uint64(s)).astype(np.uint32).view(np.float32)) for s in (0, 32)] for x in args[1:])
            r = [_ftz(x * y if kind == "mul" else x + y).view(np.uint32).astype(np.uint64) for x, y in zip(a, b)]
            put(d, r[0] | (r[1] << np.uint64(32)), mask)
        elif op.startswith("cvt."):
            self.convert(op, args, mask, ftz)
        elif t == "f32" and kind in ("add", "mul", "sub", "max", "min"):
            a, b = f(args[1], ftz), f(args[2], ftz)
            putf({"add": np.add, "mul": np.multiply, "sub": np.subtract, "max": np.fmax, "min": np.fmin}[kind](a, b))
        elif t == "f32" and kind in ("fma", "mad"):
            a, b, c = (f(x, ftz).astype(np.float64) for x in args[1:])
            putf((a * b + c).astype(np.float32))
        elif t == "f32" and kind == "neg":
            put(d, g(args[1], "u32") ^ np.uint64(1 << 31), mask)
        elif t == "f32" and kind == "abs":
            putf(np.abs(f(args[1], ftz)))
        elif t == "f32" and kind == "rcp":
            putf((1 / f(args[1], ftz).astype(np.float64)).astype(np.float32))
        elif t == "f32" and kind == "rsqrt":
            putf((1 / np.sqrt(f(args[1], ftz).astype(np.float64))).astype(np.float32))
        elif kind == "selp":
            put(d, np.where(self.pred(args[3]), g(args[1], t), g(args[2], t)), mask)
        elif kind == "setp":
            a, b = (self.signed(x, t) if t[0] == "s" else g(x, t) for x in args[1:3])
            put(d, {"gt": a > b, "lt": a < b, "ge": a >= b, "le": a <= b, "eq": a == b, "ne": a != b}[parts[1]], mask)
        elif kind in ("and", "or", "xor") and t != "pred":
            a, b = g(args[1], t), g(args[2], t)
            put(d, {"and": a & b, "or": a | b, "xor": a ^ b}[kind], mask)
        elif kind == "shl":
            put(d, _wrap(g(args[1], t) << g(args[2], "u32"), t), mask)
        elif kind == "shr":
            v = self.signed(args[1], t) if t[0] == "s" else g(args[1], t)
            put(d, _wrap(v >> g(args[2], "u32").astype(v.dtype), t), mask)
        elif kind in ("add", "sub", "min", "max", "div", "rem") and t[0] in "su":
            a, b = self.signed(args[1], t), self.signed(args[2], t)
            if t[0] == "u":
                a, b = g(args[1], t).astype(np.int64), g(args[2], t).astype(np.int64)
            if kind in ("div", "rem"):
                b = np.where(mask, b, 1)
                q = np.sign(a) * np.sign(b) * (np.abs(a) // np.abs(b))
                v = q if kind == "div" else a - q * b
            else:
                v = {"add": np.add, "sub": np.subtract, "min": np.minimum, "max": np.maximum}[kind](a, b)
            put(d, _wrap(v, t), mask)
        elif kind in ("mul", "mad"):
            a, b = (self.signed(x, t) if t[0] == "s" else g(x, t).astype(np.int64) for x in args[1:3])
            v = a * b
            wide = "wide" in parts
            out = "s64" if wide else t
            if kind == "mad":
                v = v + self.signed(args[3], out)
            put(d, _wrap(v, out), mask)
        elif kind == "prmt":
            source = g(args[1], "u32") | (g(args[2], "u32") << np.uint64(32))
            sel, v = int(args[3], 0), np.zeros(self.n, np.uint64)
            for i in range(4):
                s = sel >> (4 * i) & 15
                byte = source >> np.uint64(8 * (s & 7)) & np.uint64(255)
                if s & 8:
                    byte = np.where(byte & np.uint64(128), 255, 0).astype(np.uint64)
                v |= byte << np.uint64(8 * i)
            put(d, v, mask)
        elif kind == "max" and t in ("bf16", "bf16x2", "f16", "f16x2"):
            lanes, cast = (2 if t.endswith("x2") else 1), (_bf16 if "bf16" in t else _f16)
            v = np.zeros(self.n, np.uint64)
            for i in range(lanes):
                a, b = ((g(x, "b32") >> np.uint64(16 * i)).astype(np.uint16) for x in args[1:3])
                pick = ~(cast(a) < cast(b))
                nan = np.isnan(cast(a))
                v |= np.where(nan, b, np.where(pick, a, b)).astype(np.uint64) << np.uint64(16 * i)
            put(d, v, mask)
        elif op.startswith("shfl.sync"):
            mode, lane = parts[2], np.arange(self.n) % 32
            warps = mask.reshape(-1, 32)
            assert (warps.all(1) | ~warps.any(1)).all() and (g(args[4], "u32") == 0xFFFFFFFF).all(), "partial warp"
            offset = int(g(args[2], "u32")[mask][0])
            source = {"down": lane + offset, "xor": lane ^ offset, "bfly": lane ^ offset}[mode]
            source = np.where(source < 32, source, lane)
            put(d.split("|")[0], g(args[1], "u32")[np.arange(self.n) // 32 * 32 + source], mask)
        elif op.startswith("redux.sync.max.u32"):
            warps = mask.reshape(-1, 32)
            assert (warps.all(1) | ~warps.any(1)).all(), "partial warp"
            put(d, np.repeat(g(args[1], "u32").reshape(-1, 32).max(1), 32), mask)
        else:
            raise NotImplementedError((op, args))

    def convert(self, op, args, mask, ftz):
        g, d = self.get, args[0]
        if op in ("cvt.rn.bf16.f32", "cvt.rn.f16.f32"):
            self.put(d, (_to_bf16 if "bf16" in op else _to_f16)(self.f(args[1])), mask)
        elif op in ("cvt.f32.bf16", "cvt.f32.f16", "cvt.ftz.f32.f16"):
            v = (_bf16 if "bf16" in op else _f16)(g(args[1], "b16").astype(np.uint16))
            self.put(d, v.astype(np.float32).view(np.uint32), mask)
        elif op in ("cvt.rn.bf16x2.f32", "cvt.rn.f16x2.f32"):
            cast = _to_bf16 if "bf16" in op else _to_f16
            high, low = cast(self.f(args[1])).astype(np.uint64), cast(self.f(args[2])).astype(np.uint64)
            self.put(d, low | (high << np.uint64(16)), mask)
        elif op in ("cvt.rni.s32.bf16", "cvt.rni.s32.f16", "cvt.rni.ftz.s32.f32"):
            v = self.f(args[1], ftz) if op.endswith("f32") else (_bf16 if "bf16" in op else _f16)(g(args[1], "b16").astype(np.uint16))
            v = np.nan_to_num(np.rint(v.astype(np.float64)), nan=0)
            self.put(d, _wrap(np.clip(v, -2**31, 2**31 - 1).astype(np.int64), "s32"), mask)
        elif op.startswith("cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.bf16x2"):
            # S2F6 has steps of 1/64. The UE8M0 scale 0x85 divides by 64, so a step is one integer.
            assert (g(args[2], "b16")[mask] == 0x8585).all()
            v = np.zeros(self.n, np.uint64)
            for i in range(2):
                x = _bf16((g(args[1], "b32") >> np.uint64(16 * i)).astype(np.uint16)).astype(np.float64)
                v |= (np.clip(np.rint(x), -128, 127).astype(np.int64) & 255).astype(np.uint64) << np.uint64(8 * i)
            self.put(d, v, mask)
        elif op == "cvt.pack.sat.s8.s32.b32":
            high, low = (np.clip(self.signed(x, "s32"), -128, 127) & 255 for x in args[1:3])
            base = g(args[3], "u32")
            self.put(d, (base & np.uint64(0xFFFF)) << np.uint64(16) | (high << 8 | low).astype(np.uint64), mask)
        elif op in ("cvt.rn.f32.s32", "cvt.rn.f32.u32"):
            self.put(d, self.signed(args[1], "s32").astype(np.float32).view(np.uint32), mask)
        elif op in ("cvt.s64.s32", "cvt.u64.u32", "cvt.u32.u16", "cvt.u32.u64", "cvt.u16.u32"):
            to, source = op.split(".")[1:]
            self.put(d, _wrap(self.signed(args[1], source) if source[0] == "s" else g(args[1], source), to), mask)
        else:
            raise NotImplementedError((op, args))

    def tma(self, tensor, row, dst):
        """One [1, chunks, 64] tile of 16-bit elements in the 128-byte swizzled layout."""
        source = np.zeros(tensor["chunks"] * 128, np.uint8)
        k = tensor["columns"] * 2
        source[:k] = self.mem[tensor["base"] + row * k:tensor["base"] + (row + 1) * k]
        at = np.arange(len(source))
        self.smem[dst + (at ^ ((at >> 7 & 7) << 4))] = source


def _wrap(v, t):
    w = _type_width(t)
    v = np.asarray(v).astype(np.int64).view(np.uint64) if np.asarray(v).dtype != np.uint64 else v
    return v if w == 8 else v & np.uint64((1 << (8 * w)) - 1)


def _ftz(v):
    return np.where(np.abs(v) < np.float32(1.1754943508222875e-38), np.copysign(np.float32(0), v), v).astype(np.float32)


def _bf16(v):
    return (v.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f16(v):
    return v.view(np.float16)


def _to_bf16(v):
    bits = v.view(np.uint32).astype(np.uint64)
    low, high = bits & np.uint64(0xFFFF), bits >> np.uint64(16)
    up = (low > 0x8000) | ((low == 0x8000) & (high & np.uint64(1)).astype(bool))
    return np.where(np.isnan(v), 0x7FFF, high + up).astype(np.uint16)


def _to_f16(v):
    with np.errstate(over="ignore"):
        return v.astype(np.float16).view(np.uint16)
