"""Integration smoke for atomic Redis rate-limits (run inside Compose)."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from app.infra.redis_limits import RedisLimiter


def expect(value: int, *, allowed: bool) -> None:
    """Check that the Lua response reflects the expected quota decision."""
    if (value == 0) != allowed:
        raise AssertionError(f"Expected allowed={allowed}, Redis returned retry={value}")


def check_last_slot(prefix: str) -> None:
    """Race two independent Redis clients for the last slot and release all leases."""
    first, second = RedisLimiter(), RedisLimiter()
    reserved = [f"{prefix}:reserved:{number}" for number in range(3)]
    contenders = [f"{prefix}:contender:{number}" for number in range(2)]
    barrier = Barrier(2, timeout=5)

    def acquire(limiter: RedisLimiter, token: str) -> bool:
        barrier.wait()
        return limiter.acquire_call(token)

    try:
        for token in reserved:
            assert first.acquire_call(token), "Unexpected occupied LLM slot"
        with ThreadPoolExecutor(max_workers=2) as pool:
            left = pool.submit(acquire, first, contenders[0])
            right = pool.submit(acquire, second, contenders[1])
            assert int(left.result()) + int(right.result()) == 1, "Exactly one caller must win"
    finally:
        for token in reserved + contenders:
            first.release_call(token)
        first.redis.close()
        second.redis.close()


def main() -> None:
    """Verify Redis quota, capacity and cleanup for an isolated deployment."""
    limiter = RedisLimiter()
    prefix = uuid.uuid4().hex
    ip = f"{prefix}:assistant"
    identities = [f"{prefix}:user:{i}" for i in range(5)]
    for identity in identities[:4]:
        expect(limiter.check(identity, ip, "assistant"), allowed=True)
    expect(limiter.check(identities[0], ip, "assistant"), allowed=False)
    expect(limiter.check(identities[4], ip, "assistant"), allowed=False)
    # The fifth identity must not lose its personal token when the shared IP is full.
    expect(limiter.check(identities[4], f"{prefix}:different-ip", "assistant"), allowed=True)

    read_ip = f"{prefix}:read"
    for user_index in range(4):
        identity = f"{prefix}:reader:{user_index}"
        for _ in range(30):
            expect(limiter.check(identity, read_ip, "read"), allowed=True)
    extra = f"{prefix}:reader:extra"
    expect(limiter.check(extra, read_ip, "read"), allowed=False)
    expect(limiter.check(extra, f"{prefix}:read-other-ip", "read"), allowed=True)
    check_last_slot(prefix)
    limiter.redis.close()
    print("Redis Lua checks OK: per-identity, shared IP ceiling, atomic last slot, no leaked leases")


if __name__ == "__main__":
    main()
