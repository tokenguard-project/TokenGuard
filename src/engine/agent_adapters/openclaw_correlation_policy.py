"""Time windows of an OpenClaw correlation record.

- ``CORRELATION_TTL_SECONDS``: the binding window of a call that is not
  running -- from registration, and again from its after event.
- ``CORRELATION_IN_FLIGHT_MAX_SECONDS``: the hard cap of a call whose before
  arrived but whose after has not; only this cap closes it without an after
  (a crashed host).

The evidence recorder writes these into ``expires_at``; the coordinator only
compares ``expires_at`` with the clock.
"""

CORRELATION_TTL_SECONDS = 300
CORRELATION_IN_FLIGHT_MAX_SECONDS = 86400
