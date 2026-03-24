from __future__ import annotations
import logging, sys, time
from functools import wraps
from pathlib import Path

LOG_DIR = Path(__file__).parent.parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

_BUILTIN = frozenset([
    "name","msg","args","levelname","levelno","pathname","filename",
    "module","lineno","funcName","created","msecs","relativeCreated",
    "thread","threadName","processName","process","message","asctime",
    "exc_info","exc_text","stack_info","taskName",
])

def _fmt_extras(record):
    extras = {k: v for k, v in record.__dict__.items()
              if k not in _BUILTIN and not k.startswith("_")}
    return ("  " + "  ".join(f"{k}={v}" for k, v in extras.items())) if extras else ""

class ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG:    "\033[36m",
        logging.INFO:     "\033[32m",
        logging.WARNING:  "\033[33m",
        logging.ERROR:    "\033[31m",
        logging.CRITICAL: "\033[35m",
    }
    RESET = "\033[0m"
    DIM   = "\033[2m"

    def format(self, record):
        color = self.COLORS.get(record.levelno, self.RESET)
        base  = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s", "%H:%M:%S"
        )
        msg   = base.format(record)
        extra = _fmt_extras(record)
        return f"{color}{msg}{self.RESET}{self.DIM}{extra}{self.RESET}"

class FileFormatter(logging.Formatter):
    """文件日志：带 extra 字段，方便溯源和 grep。"""

    def format(self, record):
        # 先让父类填充 record.message
        record.message = record.getMessage()
        ts     = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        extra  = _fmt_extras(record)
        result = f"{ts} | {record.levelname:<8} | {record.name} | {record.message}{extra}"
        if record.exc_info:
            result += "\n" + self.formatException(record.exc_info)
        return result

def _build(name):
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(ColorFormatter())
    log.addHandler(ch)
    fh = logging.FileHandler(LOG_DIR / "finhelper.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(FileFormatter())
    log.addHandler(fh)
    eh = logging.FileHandler(LOG_DIR / "error.log", encoding="utf-8")
    eh.setLevel(logging.ERROR)
    eh.setFormatter(FileFormatter())
    log.addHandler(eh)
    log.propagate = False
    return log

def get_logger(name):
    return _build(name)

def log_time(task_name=""):
    def decorator(func):
        name = task_name or func.__name__
        log  = get_logger(func.__module__)
        @wraps(func)
        def wrapper(*args, **kwargs):
            t = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                log.info(f"OK {name}", extra={"ms": f"{(time.perf_counter()-t)*1000:.0f}"})
                return result
            except Exception as e:
                log.error(f"FAIL {name}: {e}",
                          extra={"ms": f"{(time.perf_counter()-t)*1000:.0f}"}, exc_info=True)
                raise
        return wrapper
    return decorator

class timer:
    def __init__(self, name, logger=None):
        self.name = name
        self.log  = logger or get_logger("timer")
    def __enter__(self):
        self._t = time.perf_counter()
        self.log.debug(f"start {self.name}")
        return self
    def __exit__(self, et, ev, tb):
        ms = (time.perf_counter()-self._t)*1000
        if et is None:
            self.log.info(f"done {self.name}", extra={"ms": f"{ms:.0f}"})
        else:
            self.log.error(f"fail {self.name}: {ev}", extra={"ms": f"{ms:.0f}"})
        return False

class AgentTracer:
    def __init__(self, agent):
        self.log = get_logger(agent)
        self._n  = 0
    def start(self, inp):
        self._n += 1
        self.log.info(f"[#{self._n}] start", extra={"input": inp[:80]})
    def tool_call(self, tool, params):
        self.log.info(f"[#{self._n}] -> {tool}", extra={"params": str(params)[:100]})
    def tool_result(self, tool, result):
        self.log.info(f"[#{self._n}] <- {tool}", extra={"result": str(result)[:100]})
    def retry(self, reason, attempt):
        self.log.warning(f"[#{self._n}] retry#{attempt}", extra={"reason": reason})
    def end(self, out):
        self.log.info(f"[#{self._n}] done", extra={"output": out[:80]})
    def error(self, msg):
        self.log.error(f"[#{self._n}] error: {msg}", exc_info=True)
