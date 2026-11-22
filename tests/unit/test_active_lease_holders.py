import threading

from yunshu_engine.engine import Engine


def bare():
    e = Engine.__new__(Engine)
    e._active_count = 0
    e._active_count_lock = threading.Lock()
    e._lease_holders = {}
    e._lease_seq = 0
    return e


def test_a_lease_names_its_holder_until_released():
    e = bare()
    a, b = e._take_active_lease("stream"), e._take_active_lease("generate")
    assert e.has_active_requests() and len(e.active_lease_holders()) == 2
    e._release_active_lease(token=a)
    assert [h.split()[0] for h in e.active_lease_holders()] == ["generate"]
    e._release_active_lease(token=b)
    assert not e.has_active_requests() and e.active_lease_holders() == []
