"""Tiny dummy-weight DeepSeek-V3.2 for XPU sparse-MLA / HiSparse bring-up.

Mirrors the shrunk config of tests/v1/e2e/general/test_hisparse.py.

Besides a plain greedy run, it supports a refactor workflow:

  # 1. Before changing code: record goldens and the call tree.
  python run_dsv32_tiny.py --force-mqa --save-golden golden_main.json \
      --save-attn attn_main.pt --trace trace_main.txt

  # 2. After each change: compare and diff the call tree.
  python run_dsv32_tiny.py --force-mqa --compare-golden golden_main.json \
      --compare-attn attn_main.pt --trace trace_new.txt
  diff trace_main.txt trace_new.txt

Notes:
  * Dummy weights only prove the refactor is behavior-preserving (same
    tokens before/after); they say nothing about real-model accuracy.
  * Measured on XPU: the dummy model's final logits barely depend on
    attention (sm_scale x0 moves logprobs by only ~5e-4, same tokens), so the
    token/logprob golden only proves the pipeline runs. Use --save-attn /
    --compare-attn to compare per-layer sparse MLA outputs; that is the real
    regression signal. Run --selftest-perturb-scale once to prove a check
    is sensitive.
  * --tp N (N > 1) runs one process per rank under torchrun with vLLM's
    external_launcher, so the in-process attention hooks see each rank's
    heads; attention files get a ".rank<r>" suffix:
      torchrun --nproc-per-node 2 run_dsv32_tiny.py --tp 2 --long \
          --save-attn attn_tp2.pt
  * --force-mqa routes every prefill through the sparse MQA path, matching
    the current XPU backend, so outputs stay comparable token for token.
"""

import argparse
import json
import os
import sys
import threading
from collections.abc import Callable

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch  # noqa: E402

import vllm  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.config import AttentionConfig, HiSparseConfig  # noqa: E402
from vllm.model_executor.model_loader import dummy_loader  # noqa: E402
from vllm.platforms import current_platform  # noqa: E402

HF_OVERRIDES = {
    "num_hidden_layers": 8,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "index_topk": 128,
}

# Same as the narrow_dummy_fp8_weights fixture: keep FP8 dummy weights in +-1.
_orig_init = dummy_loader.initialize_single_dummy_weight


def _narrow_init(param: torch.Tensor, *a, **kw) -> None:
    if param.is_floating_point() and torch.finfo(param.dtype).bits == 8:
        kw.setdefault("low", -1.0)
        kw.setdefault("high", 1.0)
    _orig_init(param, *a, **kw)


dummy_loader.initialize_single_dummy_weight = _narrow_init


# --------------------------------------------------------------------------
# Call-tree tracer
# --------------------------------------------------------------------------
VLLM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(vllm.__file__)))
# Window: one call of the model runner's execute_model == one engine step.
WINDOW_FILE = os.path.join("vllm", "v1", "worker", "gpu", "model_runner.py")
WINDOW_FUNC = "execute_model"
# Noise that never matters for attention-backend work.
EXCLUDE_PREFIXES = (
    "vllm/logger.py",
    "vllm/logging_utils/",
    "vllm/envs.py",
    "vllm/tracing/",
)


class _Node:
    __slots__ = ("name", "children")

    def __init__(self, name: str):
        self.name = name
        self.children: list[_Node] = []

    def key(self) -> str:
        return self.name + "(" + ",".join(c.key() for c in self.children) + ")"


class CallTreeTracer:
    """Record vllm/ Python calls made inside the first N engine steps."""

    def __init__(self, num_steps: int, max_depth: int):
        self.num_steps = num_steps
        self.max_depth = max_depth
        self.steps: list[_Node] = []
        self._stack: list[_Node | None] = []
        self._active = False
        self._owner: int | None = None  # thread running the window

    @staticmethod
    def _rel(filename: str) -> str | None:
        if not filename.startswith(VLLM_ROOT):
            return None
        rel = os.path.relpath(filename, VLLM_ROOT)
        if not rel.startswith("vllm" + os.sep):
            return None
        if rel.startswith(EXCLUDE_PREFIXES):
            return None
        return rel

    def _profile(self, frame, event, arg) -> None:
        if event not in ("call", "return"):
            return  # ignore c_call / c_return / c_exception
        code = frame.f_code
        if not self._active:
            if (
                event == "call"
                and code.co_name == WINDOW_FUNC
                and code.co_filename.endswith(WINDOW_FILE)
                and len(self.steps) < self.num_steps
            ):
                root = _Node(f"STEP {len(self.steps)}: {code.co_qualname}")
                self.steps.append(root)
                self._stack = [root]
                self._active = True
                self._owner = threading.get_ident()
            return
        if threading.get_ident() != self._owner:
            return
        if event == "call":
            rel = self._rel(code.co_filename)
            depth = len(self._stack)
            if rel is None or depth > self.max_depth:
                self._stack.append(None)  # placeholder keeps push/pop balanced
                return
            node = _Node(f"{code.co_qualname}  [{rel}]")
            parent = next((n for n in reversed(self._stack) if n is not None), None)
            if parent is not None:
                parent.children.append(node)
            self._stack.append(node)
        else:  # return
            if self._stack:
                self._stack.pop()
            if not self._stack:
                self._active = False
                self._owner = None

    def start(self) -> None:
        sys.setprofile(self._profile)
        threading.setprofile_all_threads(self._profile)

    def stop(self) -> None:
        sys.setprofile(None)
        threading.setprofile_all_threads(None)

    @staticmethod
    def _render(node: _Node, depth: int, out: list[str], repeat: int = 1) -> None:
        suffix = f"  x{repeat}" if repeat > 1 else ""
        out.append("  " * depth + node.name + suffix)
        # Collapse consecutive identical subtrees (e.g. the 8 decoder layers).
        children = node.children
        i = 0
        while i < len(children):
            k = children[i].key()
            j = i + 1
            while j < len(children) and children[j].key() == k:
                j += 1
            CallTreeTracer._render(children[i], depth + 1, out, j - i)
            i = j

    def dump(self, path: str) -> None:
        out: list[str] = []
        for step in self.steps:
            self._render(step, 0, out)
            out.append("")
        with open(path, "w") as f:
            f.write("\n".join(out))
        print(f"TRACE wrote {len(self.steps)} step(s), {len(out)} lines -> {path}")


# --------------------------------------------------------------------------
# Per-layer attention output capture
# --------------------------------------------------------------------------
class AttnCapture:
    """Wrap every sparse MLA impl's forward_mqa and keep its outputs.

    forward_mqa exists on both the current XPU impl and SparseMLACommonImpl,
    so the same hook works before and after the refactor. Run prompts one at
    a time so each call holds a single request and row order is fixed.

    The indexer's top-k is not deterministic with dummy weights (many tied
    scores), which alone moves attention outputs by ~25%. So the hook also
    records the logical top-k each call consumed and, when given a golden,
    replays it: the backend under test then sees exactly the golden inputs.
    """

    def __init__(self, llm: LLM, replay: list[dict] | None = None):
        layers = llm.llm_engine.vllm_config.compilation_config.static_forward_context
        self.out: dict[str, list[torch.Tensor]] = {}
        self.topk: dict[str, list[torch.Tensor]] = {}
        self.replay = replay
        self.prompt_idx = 0
        self.layer_names: list[str] = []
        self.topk_mismatch_rows = 0
        self.topk_rows = 0
        for name, layer in layers.items():
            impl = getattr(layer, "impl", None)
            if impl is None or not getattr(impl, "is_sparse", False):
                continue
            if not hasattr(impl, "forward_mqa"):
                continue
            self.layer_names.append(name)
            impl.forward_mqa = self._wrap(name, impl, impl.forward_mqa)
        if not self.layer_names:
            raise RuntimeError("AttnCapture: no sparse MLA layers found")
        mode = "replaying golden top-k" if replay else "recording"
        print(f"ATTN capturing {len(self.layer_names)} sparse MLA layers ({mode})")

    def _wrap(self, name: str, impl, fn: Callable) -> Callable:
        def wrapped(q, *a, **kw):
            n = q[0].shape[0] if isinstance(q, tuple) else q.shape[0]
            buf = impl.topk_indices_buffer
            assert buf is not None
            view = buf[:n]
            now_topk = view.detach().cpu().clone()
            call = len(self.out.get(name, []))
            if self.replay is not None:
                golden = self.replay[self.prompt_idx]["topk"][name][call]
                # Informational: did the indexer pick the same sets?
                same = (now_topk.sort(dim=-1).values == golden.sort(dim=-1).values)
                self.topk_rows += same.shape[0]
                self.topk_mismatch_rows += int((~same.all(dim=-1)).sum())
                view.copy_(golden.to(view.device))
                now_topk = golden
            self.topk.setdefault(name, []).append(now_topk)
            result = fn(q, *a, **kw)
            out = result[0] if isinstance(result, tuple) else result
            self.out.setdefault(name, []).append(out.detach().float().cpu().clone())
            return result

        return wrapped

    def pop(self) -> dict:
        rec = {"out": self.out, "topk": self.topk}
        self.out, self.topk = {}, {}
        self.prompt_idx += 1
        return rec


class DeviceAttnReplay:
    """Graph-safe version of AttnCapture's replay + capture.

    AttnCapture reads tensors on the host, and it wraps instances after the
    engine is built, so CUDA/XPU graphs captured during init never see it.
    This hook is installed on the class before the engine exists and does
    only device work, so it is captured into the graphs and runs on replay:

      * per layer, the golden top-k of every call is flattened into one device
        tensor, with a device table of each call's first row;
      * a device counter picks the current call; its golden rows are copied
        into topk_indices_buffer before attention, and the output is
        index_copy'd into a preallocated buffer after it; the counter is then
        incremented.

    Profile/warmup/capture runs also go through the hook (indices are
    clamped), so reset() must be called once the engine is built. Prompts
    must run in the same order and batching as when the golden was saved.
    """

    def __init__(self, golden: list[dict]):
        from vllm.model_executor.layers.attention.sparse_mla_attention import (
            SparseMLACommonImpl,
        )

        self.golden = golden
        self.layer_names = list(golden[0]["topk"])
        self.state: dict[str, dict] = {}
        self.py_calls = 0
        orig = SparseMLACommonImpl.forward_mqa
        hook = self

        def wrapped(impl, q, kv_cache, attn_metadata, layer):
            st = hook._layer_state(layer.layer_name, impl)
            hook.py_calls += 1
            n = q[0].shape[0] if isinstance(q, tuple) else q.shape[0]
            view = impl.topk_indices_buffer[:n]
            # index_select, not offsets[call]: a 0-d index tensor syncs.
            call = st["counter"].clamp(max=st["num_calls"] - 1).view(1)
            rows = (st["offsets"].index_select(0, call) + st["arange"][:n]).clamp_(
                max=st["num_rows"] - 1
            )
            st["now_topk"].index_copy_(0, rows, view)
            view.copy_(st["topk"].index_select(0, rows))
            result = orig(impl, q, kv_cache, attn_metadata, layer)
            out = result[0] if isinstance(result, tuple) else result
            st["out"].index_copy_(0, rows, out.float())
            st["counter"].add_(1)
            return result

        SparseMLACommonImpl.forward_mqa = wrapped
        print(f"ATTN device replay hook on {len(self.layer_names)} layers")

    def _layer_state(self, name: str, impl) -> dict:
        st = self.state.get(name)
        if st is not None:
            return st
        buf = impl.topk_indices_buffer
        dev = buf.device
        topk = [t for p in self.golden for t in p["topk"][name]]
        outs = [o for p in self.golden for o in p["out"][name]]
        sizes = [t.shape[0] for t in topk]
        starts = [0]
        for s in sizes[:-1]:
            starts.append(starts[-1] + s)
        all_topk = torch.cat(topk).to(device=dev, dtype=buf.dtype)
        st = {
            "sizes": sizes,
            "num_calls": len(sizes),
            "num_rows": all_topk.shape[0],
            "topk": all_topk,
            "now_topk": torch.zeros_like(all_topk),
            "offsets": torch.tensor(starts, dtype=torch.long, device=dev),
            "arange": torch.arange(buf.shape[0], dtype=torch.long, device=dev),
            "out": torch.zeros(
                (all_topk.shape[0], *outs[0].shape[1:]),
                dtype=torch.float32,
                device=dev,
            ),
            "counter": torch.zeros((), dtype=torch.long, device=dev),
        }
        self.state[name] = st
        return st

    def reset(self) -> None:
        missing = set(self.layer_names) - set(self.state)
        if missing:
            raise RuntimeError(f"device replay: layers never called: {missing}")
        # The buffers were made inside the engine's inference mode.
        with torch.inference_mode():
            for st in self.state.values():
                st["counter"].zero_()
                st["out"].zero_()
                st["now_topk"].zero_()
        self.py_calls = 0

    def records(self) -> list[dict]:
        """Rebuild AttnCapture.pop()-style per-prompt records."""
        per_prompt = [len(p["topk"][self.layer_names[0]]) for p in self.golden]
        recs: list[dict] = [{"out": {}, "topk": {}} for _ in self.golden]
        for name in self.layer_names:
            st = self.state[name]
            outs = st["out"].cpu().split(st["sizes"])
            nows = st["now_topk"].cpu().split(st["sizes"])
            i = 0
            for p, k in enumerate(per_prompt):
                recs[p]["out"][name] = list(outs[i : i + k])
                recs[p]["topk"][name] = list(nows[i : i + k])
                i += k
        return recs

    def report(self) -> bool:
        ok = True
        dev_calls = 0
        mismatch = rows = 0
        for name in self.layer_names:
            st = self.state[name]
            c = int(st["counter"].item())
            dev_calls += c
            if c != st["num_calls"]:
                print(f"ATTN {name}: {c} device calls, golden has {st['num_calls']}")
                ok = False
            now = st["now_topk"].cpu().sort(dim=-1).values
            ref = st["topk"].cpu().sort(dim=-1).values
            rows += now.shape[0]
            mismatch += int((now != ref).any(dim=-1).sum())
        print(
            f"ATTN device replay: {dev_calls} calls ran on device, "
            f"{self.py_calls} went through Python "
            f"({dev_calls - self.py_calls} graph replays)"
        )
        print(
            f"ATTN indexer top-k (info only): {mismatch}/{rows} rows "
            "picked a different set than golden"
        )
        return ok


def compare_attn(ref: list[dict], now: list[dict], rtol: float) -> bool:
    if len(ref) != len(now):
        print(f"ATTN MISMATCH: {len(ref)} golden prompts vs {len(now)} now")
        return False
    ok = True
    overall = 0.0
    for i, (rp, np_) in enumerate(zip(ref, now)):
        rp, np_ = rp["out"], np_["out"]
        if list(rp) != list(np_):
            print(f"ATTN prompt {i}: layer set differs")
            ok = False
            continue
        worst_layer, worst = None, 0.0
        for layer in rp:
            rs, ns = rp[layer], np_[layer]
            if len(rs) != len(ns):
                print(f"ATTN prompt {i} {layer}: {len(rs)} calls golden vs {len(ns)} now")
                ok = False
                continue
            for step, (r, n) in enumerate(zip(rs, ns)):
                if r.shape != n.shape:
                    print(f"ATTN prompt {i} {layer} call {step}: shape {tuple(r.shape)} vs {tuple(n.shape)}")
                    ok = False
                    continue
                rel = ((r - n).abs().max() / r.abs().max().clamp_min(1e-6)).item()
                if rel > worst:
                    worst, worst_layer = rel, f"{layer} call {step}"
        overall = max(overall, worst)
        print(f"  prompt {i}: worst rel diff {worst:.3e} at {worst_layer}")
    ok = ok and overall <= rtol
    print(f"ATTN max rel diff {overall:.3e} (rtol {rtol:g})")
    print("ATTN RESULT:", "PASS" if ok else "FAIL")
    return ok


# --------------------------------------------------------------------------
# Golden tokens
# --------------------------------------------------------------------------
def save_golden(
    path: str, tokens: list[list[int]], logprobs: list, meta: dict
) -> None:
    with open(path, "w") as f:
        json.dump({"meta": meta, "tokens": tokens, "logprobs": logprobs}, f)
    print(f"GOLDEN saved -> {path}")


def _compare_logprobs(ref: list, now: list, atol: float) -> tuple[bool, float]:
    """Per prompt, per step: same top-k token ids and |logprob diff| <= atol."""
    ok, worst = True, 0.0
    for i, (rp, np_) in enumerate(zip(ref, now)):
        for step, (rs, ns) in enumerate(zip(rp, np_)):
            rd, nd = dict(rs), dict(ns)
            # Tail ranks are near-ties that swap run to run; compare the
            # logprobs of tokens present in both top-k lists.
            common = set(rd) & set(nd)
            if not common:
                print(f"  prompt {i} step {step}: no common top-k tokens")
                ok = False
                continue
            d = max(abs(rd[t] - nd[t]) for t in common)
            worst = max(worst, d)
    if worst > atol:
        ok = False
    return ok, worst


def compare_golden(
    path: str, tokens: list[list[int]], logprobs: list, meta: dict, atol: float
) -> bool:
    with open(path) as f:
        golden = json.load(f)
    for k, v in golden["meta"].items():
        if k in ("backend",):
            continue  # expected to change during a backend refactor
        if meta.get(k) != v:
            print(f"GOLDEN WARNING: meta '{k}' differs: golden={v!r} now={meta.get(k)!r}")
    ok = True
    ref = golden["tokens"]
    if len(ref) != len(tokens):
        print(f"GOLDEN MISMATCH: {len(ref)} golden outputs vs {len(tokens)} now")
        return False
    for i, (a, b) in enumerate(zip(ref, tokens)):
        if a == b:
            print(f"  prompt {i}: OK ({len(a)} tokens)")
            continue
        ok = False
        first = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"  prompt {i}: MISMATCH at token {first}: golden={a[first:first + 4]} now={b[first:first + 4]}")
    lp_ok, worst = _compare_logprobs(golden["logprobs"], logprobs, atol)
    print(f"  logprobs: max |diff| = {worst:.3e} (atol {atol:g}) -> {'OK' if lp_ok else 'MISMATCH'}")
    ok = ok and lp_ok
    print("GOLDEN RESULT:", "PASS" if ok else "FAIL")
    return ok


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build_prompts(long: bool = False) -> tuple[list[dict], list[dict]]:
    """Round 1 fills the cache; round 2 reuses a prefix (cached context)."""
    n_a, n_b, n_prefix, n_new = (3001, 600, 1920, 600) if long else (257, 100, 192, 80)
    long_a = [1000 + i % 64 for i in range(n_a)]
    short_b = [2000 + i % 64 for i in range(n_b)]
    # Shares the first n_prefix tokens (full blocks of 64) with long_a.
    prefix_hit = long_a[:n_prefix] + [3000 + i % 64 for i in range(n_new)]
    round1 = [{"prompt_token_ids": long_a}, {"prompt_token_ids": short_b}]
    round2 = [{"prompt_token_ids": prefix_hit}]
    return round1, round2


def install_op_counter() -> dict[str, torch.Tensor]:
    """Wrap the HiSparse cache ops to count calls and host rows copied.

    The counters are device tensors updated with device ops only, so the
    counting is captured into graphs and keeps counting on replay. Zero them
    once the engine is built (profile/capture runs also call the ops).
    """
    from vllm.v1.hisparse import backend as hs_backend

    # Under torchrun each rank runs on its local device.
    dev = torch.device(current_platform.device_type, int(os.environ.get("LOCAL_RANK", "0")))
    counts = {
        k: torch.zeros((), dtype=torch.long, device=dev)
        for k in (
            "resolve_calls",
            "compact_calls",
            "compact_host_rows",
            "plan_calls",
            "plan_host_rows",
            "invalidate_calls",
        )
    }

    class Counting:
        def __init__(self, ops):
            self._ops = ops

        def hisparse_resolve_residency(self, *a, **kw):
            counts["resolve_calls"].add_(1)
            return self._ops.hisparse_resolve_residency(*a, **kw)

        def hisparse_gather_compact(self, host, hot, g, dst, n):
            top_k = g.shape[1]
            cols = torch.arange(top_k, device=g.device)
            live = (cols[None] < n.clamp(0, top_k)[:, None]) & (g >= 0) & (dst >= 0)
            counts["compact_calls"].add_(1)
            counts["compact_host_rows"].add_(live.sum())
            return self._ops.hisparse_gather_compact(host, hot, g, dst, n)

        def hisparse_gather_plan(self, host, hot, g, dst, mask):
            live = (mask != 0) & (g >= 0) & (dst >= 0)
            counts["plan_calls"].add_(1)
            counts["plan_host_rows"].add_(live.sum())
            return self._ops.hisparse_gather_plan(host, hot, g, dst, mask)

        def hisparse_invalidate_written_slots(self, *a, **kw):
            counts["invalidate_calls"].add_(1)
            return self._ops.hisparse_invalidate_written_slots(*a, **kw)

    cls = hs_backend.XPUHiSparseBackend
    orig = cls.create_cache_ops

    def create_cache_ops(self, runtime):
        return Counting(orig(self, runtime))

    cls.create_cache_ops = create_cache_ops
    return counts


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V3.2")
    p.add_argument("--hisparse", action="store_true")
    p.add_argument(
        "--long",
        action="store_true",
        help="~3k-token prompts (max_model_len 4096): far more context than "
        "the hot buffer, so HiSparse must read rows from host memory.",
    )
    p.add_argument("--device-buffer-size", type=int, default=512)
    p.add_argument(
        "--serial",
        action="store_true",
        help="One prompt per generate() so batch composition cannot differ.",
    )
    p.add_argument(
        "--graph",
        action="store_true",
        help="FULL_AND_PIECEWISE graphs instead of eager (no --save-attn: it "
        "reads tensors on the host). --compare-attn "
        "switches to the graph-safe device replay hook.",
    )
    p.add_argument(
        "--device-replay",
        action="store_true",
        help="Use the graph-safe device replay hook for --compare-attn even "
        "in eager mode (to check the hook itself against AttnCapture).",
    )
    p.add_argument(
        "--native-indexer-write",
        action="store_true",
        help="Skip vLLM's strided indexer-cache workaround; needs a "
        "vllm-xpu-kernels build with the block-stride fix.",
    )
    p.add_argument(
        "--count-ops",
        action="store_true",
        help="Count HiSparse op calls and the host rows they copy "
        "(device counters, works with --graph).",
    )
    p.add_argument("--num-gpu-blocks", type=int, default=None)
    p.add_argument(
        "--tp",
        type=int,
        default=1,
        help="Tensor parallel size; > 1 must be launched with torchrun.",
    )
    p.add_argument("--attention-backend", default=None)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument(
        "--force-mqa",
        action="store_true",
        help="Route all prefills through sparse MQA (keeps refactor outputs "
        "comparable to the current XPU backend).",
    )
    p.add_argument("--save-golden", metavar="PATH")
    p.add_argument("--num-logprobs", type=int, default=5)
    p.add_argument(
        "--save-attn",
        metavar="PATH",
        help="Save per-layer sparse MLA outputs (prompts run one at a time).",
    )
    p.add_argument("--compare-attn", metavar="PATH")
    p.add_argument(
        "--attn-rtol",
        type=float,
        default=1e-2,
        help="Max allowed (max|diff| / max|golden|) per layer call.",
    )
    p.add_argument(
        "--logprob-atol",
        type=float,
        default=1e-3,
        help="Max allowed |logprob| difference vs golden (top-k at every step).",
    )
    p.add_argument(
        "--selftest-perturb-scale",
        type=float,
        default=None,
        metavar="F",
        help="Harness self-test (current XPU backend only): multiply the sparse "
        "MLA softmax scale by F. --compare-golden must then FAIL.",
    )
    p.add_argument("--compare-golden", metavar="PATH")
    p.add_argument("--trace", metavar="PATH", help="Write the vllm/ call tree.")
    p.add_argument(
        "--trace-steps",
        type=int,
        default=2,
        help="Engine steps to trace (default 2: first prefill + first decode).",
    )
    p.add_argument("--trace-max-depth", type=int, default=40)
    args = p.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    if args.tp > 1:
        if "RANK" not in os.environ:
            p.error("--tp > 1 needs torchrun --nproc-per-node <tp>")
        # One attention file per rank: each holds that rank's heads.
        for name in ("save_attn", "compare_attn"):
            if getattr(args, name):
                setattr(args, name, f"{getattr(args, name)}.rank{rank}")

    attn_kwargs: dict = {}
    if args.force_mqa:
        attn_kwargs["sparse_mla_force_mqa"] = True
    if args.hisparse:
        attn_kwargs["hisparse_config"] = HiSparseConfig(
            device_buffer_size=args.device_buffer_size
        )

    kwargs = dict(
        model=args.model,
        load_format="dummy",
        hf_overrides=HF_OVERRIDES,
        block_size=64,
        max_model_len=4096 if args.long else 320,
        max_num_batched_tokens=1024,
        max_num_seqs=4,
        enforce_eager=not args.graph,
        enable_prefix_caching=True,
        attention_backend=args.attention_backend,
        num_gpu_blocks_override=args.num_gpu_blocks,
        seed=0,
    )
    if args.tp > 1:
        kwargs["tensor_parallel_size"] = args.tp
        kwargs["distributed_executor_backend"] = "external_launcher"
    if attn_kwargs:
        kwargs["attention_config"] = AttentionConfig(**attn_kwargs)
    if args.graph:
        kwargs["compilation_config"] = {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 2, 4],
        }
    if args.hisparse:
        kwargs["kv_transfer_config"] = {
            "kv_connector": "HiSparseConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"host_pool_gib": 1},
        }

    if args.selftest_perturb_scale is not None:
        from vllm.v1.attention.backends.mla import xpu_mla_sparse as _xms

        _orig_kernel = _xms.triton_bf16_mla_sparse_interface
        factor = args.selftest_perturb_scale

        def _perturbed(*a, sm_scale, **kw):
            return _orig_kernel(*a, sm_scale=sm_scale * factor, **kw)

        _xms.triton_bf16_mla_sparse_interface = _perturbed
        print(f"SELFTEST: sparse MLA sm_scale multiplied by {factor}")

    if args.native_indexer_write:
        import vllm._custom_ops as custom_ops

        custom_ops._has_contiguous_blocks = lambda kv_cache: True
    op_counts = install_op_counter() if args.count_ops else None
    attn_golden = torch.load(args.compare_attn) if args.compare_attn else None
    if args.graph and args.save_attn:
        p.error("--save-attn reads tensors on the host; record in eager mode")
    device_replay = (
        DeviceAttnReplay(attn_golden)
        if attn_golden is not None and (args.graph or args.device_replay)
        else None
    )
    llm = LLM(**kwargs)
    sampling = SamplingParams(
        temperature=0, max_tokens=args.max_tokens, logprobs=args.num_logprobs
    )
    round1, round2 = build_prompts(args.long)

    capture: AttnCapture | None = None
    if args.save_attn or (attn_golden is not None and device_replay is None):
        capture = AttnCapture(llm, replay=attn_golden)
    if device_replay is not None:
        device_replay.reset()
    if op_counts is not None:
        for v in op_counts.values():
            v.zero_()
    # With capture, run one prompt per generate() so every captured call holds
    # a single request (batch reordering cannot permute rows).
    serial = capture is not None or device_replay is not None or args.serial
    batches = [[x] for x in round1 + round2] if serial else [round1, round2]

    tracer: CallTreeTracer | None = None
    if args.trace:
        tracer = CallTreeTracer(args.trace_steps, args.trace_max_depth)
        tracer.start()
    outs = []
    attn_records: list[dict] = []
    try:
        for bi, batch in enumerate(batches):
            outs += llm.generate(batch, sampling)
            if tracer is not None and bi == 0:
                tracer.stop()
            if capture is not None:
                attn_records.append(capture.pop())
    finally:
        if tracer is not None:
            tracer.stop()
    tokens = [list(o.outputs[0].token_ids) for o in outs]
    # Per prompt, per step: [[token_id, logprob], ...] for the top-k tokens.
    logprobs = [
        [[[tid, lp.logprob] for tid, lp in step.items()] for step in o.outputs[0].logprobs]
        for o in outs
    ]
    print("TOKENS", json.dumps(tokens))

    if tracer is not None:
        tracer.dump(args.trace)

    backend_name = "unknown"
    try:
        layers = llm.llm_engine.vllm_config.compilation_config.static_forward_context
        names = {
            layer.get_attn_backend().get_name()
            for layer in layers.values()
            if hasattr(layer, "get_attn_backend")
        }
        backend_name = ",".join(sorted(names))
    except Exception:  # best effort; only used as metadata
        pass
    meta = {
        "platform": current_platform.device_name,
        "torch": torch.__version__,
        "backend": backend_name,
        "hisparse": args.hisparse,
        "force_mqa": args.force_mqa,
        "max_tokens": args.max_tokens,
        "long": args.long,
        "graph": args.graph,
        "hf_overrides": HF_OVERRIDES,
    }
    print("META", json.dumps(meta))
    if op_counts is not None:
        print("OPS", json.dumps({k: int(v.item()) for k, v in op_counts.items()}))

    rc = 0
    if args.save_attn:
        torch.save(attn_records, args.save_attn)
        print(f"ATTN saved -> {args.save_attn}")
    if device_replay is not None:
        if not device_replay.report():
            rc = 1
        if not compare_attn(attn_golden, device_replay.records(), args.attn_rtol):
            rc = 1
    elif attn_golden is not None:
        assert capture is not None
        print(
            f"ATTN indexer top-k (info only): {capture.topk_mismatch_rows}/"
            f"{capture.topk_rows} rows picked a different set than golden"
        )
        if not compare_attn(attn_golden, attn_records, args.attn_rtol):
            rc = 1
    if args.save_golden:
        save_golden(args.save_golden, tokens, logprobs, meta)
    if args.compare_golden:
        ok = compare_golden(
            args.compare_golden, tokens, logprobs, meta, args.logprob_atol
        )
        rc = rc if ok else 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
