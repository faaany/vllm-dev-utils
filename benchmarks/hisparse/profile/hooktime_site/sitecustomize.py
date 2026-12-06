"""Per-method CPU wall-time counters for the vLLM step path (HiSparse study).

Loaded via PYTHONPATH in every process. Wraps every method of the classes in
TARGETS once their module is imported, and appends cumulative counters to
$HOOKTIME_DIR/<pid>.jsonl every 10 s. Inclusive times (nested calls are
counted in both). Diff two snapshots for a steady-state window.
"""
import importlib.abc, importlib.util, os, sys, threading, time, json, functools

# Keep the system sitecustomize behaviour.
_sys_site = "/usr/lib/python3.12/sitecustomize.py"
if os.path.exists(_sys_site):
    exec(compile(open(_sys_site).read(), _sys_site, "exec"))

OUT = os.environ.get("HOOKTIME_DIR")
TARGETS = {
    "vllm.v1.core.sched.scheduler": ["Scheduler"],
    "vllm.v1.engine.core": ["EngineCore"],
    "vllm.v1.worker.gpu.model_runner": ["GPUModelRunner"],
    "vllm.v1.worker.gpu.kv_connector": ["ActiveKVConnector"],
    "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector": [
        "HiSparseConnector", "HiSparseConnectorScheduler"],
    "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker": ["HiSparseConnectorWorker"],
    "vllm.v1.hisparse.coordinator": ["HiSparseCoordinator"],
    "vllm.v1.hisparse.runtime": None,  # every class defined in the module
}
STATS: dict[str, list] = {}


def _wrap(qual, fn):
    st = STATS.setdefault(qual, [0, 0.0])

    @functools.wraps(fn)
    def w(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            st[0] += 1
            st[1] += time.perf_counter() - t
    return w


def _patch(mod):
    names = TARGETS[mod.__name__]
    classes = [getattr(mod, n) for n in names] if names else [
        v for v in vars(mod).values() if isinstance(v, type) and v.__module__ == mod.__name__]
    for cls in classes:
        for attr, val in list(vars(cls).items()):
            if attr.startswith("__") or not callable(val) or isinstance(val, type):
                continue
            if isinstance(val, (staticmethod, classmethod)):
                continue
            try:
                setattr(cls, attr, _wrap(f"{cls.__name__}.{attr}", val))
            except (TypeError, AttributeError):
                pass


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in TARGETS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec and spec.loader:
            spec.loader = _Loader(spec.loader)
        return spec


def _dumper():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{os.getpid()}.jsonl")
    while True:
        time.sleep(10)
        if STATS:
            with open(path, "a") as f:
                f.write(json.dumps({"t": time.time(), "stats": STATS}) + "\n")


if OUT:
    sys.meta_path.insert(0, _Finder())
    threading.Thread(target=_dumper, daemon=True).start()
