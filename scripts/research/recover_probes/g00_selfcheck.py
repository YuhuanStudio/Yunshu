from . import Probe

# The first-wired probe: E8 (idle wired-limit return), a no-model job.
PROBES = [
    Probe(
        key="idle-wired-return",
        rows=("E8",),
        minutes=5,
        mem_gb=2,
        argv=("python", "scripts/research/recover_idle_wired.py"),
        engage=(r"RECOVER_IDLE_WIRED .*\"engaged\": true", r"\"returned\": true"),
        note="hold_wired_for_generation then an IdleMemory trim with no beat: the limit must return",
    ),
]
