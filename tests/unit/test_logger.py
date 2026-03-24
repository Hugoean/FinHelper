"""tests/unit/test_logger.py"""
import logging, time, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config.logger import get_logger, log_time, timer, AgentTracer


def test_get_logger_returns_logger():
    log = get_logger("test_unit")
    assert isinstance(log, logging.Logger)
    assert log.name == "test_unit"
    print("✓ test_get_logger_returns_logger")


def test_logger_has_handlers():
    log = get_logger("test_handlers")
    assert len(log.handlers) > 0
    print("✓ test_logger_has_handlers")


def test_log_time_decorator():
    log = get_logger("test_decorator")
    results = []

    @log_time("测试任务")
    def fake_task():
        results.append(1)
        return "ok"

    ret = fake_task()
    assert ret == "ok"
    assert results == [1]
    print("✓ test_log_time_decorator")


def test_log_time_decorator_propagates_exception():
    @log_time("失败任务")
    def fail_task():
        raise ValueError("测试异常")

    try:
        fail_task()
        assert False, "应该抛出异常"
    except ValueError as e:
        assert str(e) == "测试异常"
    print("✓ test_log_time_decorator_propagates_exception")


def test_timer_context_manager():
    log = get_logger("test_timer")
    with timer("测试计时", log):
        time.sleep(0.01)
    print("✓ test_timer_context_manager")


def test_agent_tracer():
    tracer = AgentTracer("test_agent")
    tracer.start("测试输入")
    tracer.tool_call("test_tool", {"key": "val"})
    tracer.tool_result("test_tool", {"result": 42})
    tracer.end("测试输出")
    print("✓ test_agent_tracer")


if __name__ == "__main__":
    test_get_logger_returns_logger()
    test_logger_has_handlers()
    test_log_time_decorator()
    test_log_time_decorator_propagates_exception()
    test_timer_context_manager()
    test_agent_tracer()
    print("\n全部通过")
