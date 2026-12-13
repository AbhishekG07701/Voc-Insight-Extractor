# Imports
import asyncio
import time
from collections.abc import Awaitable, Callable

# Type aliases
Clock = Callable[[], float]
Sleeper = Callable[[float], Awaitable[None]]


class AsyncRateLimiter:
    """
    Asynchronous rate limiter supporting burst capacity and hierarchical limits.

    The limiter supports configurable burst tolerance, temporary cooldowns,
    and an optional parent limiter. Parent schedules and cooldowns impose
    additional constraints, and each successful acquisition is committed to
    every limiter in the parent chain.
    """

    def __init__(
        self,
        requests_per_minute: float,
        burst: int = 1,
        *,
        parent: "AsyncRateLimiter | None" = None,
        clock: Clock = time.monotonic,
        sleeper: Sleeper = asyncio.sleep,
    ) -> None:
        """
        Initialize the rate limiter with rate, burst, and timing dependencies.

        Args:
            requests_per_minute (float): The maximum number of requests allowed per minute.
            burst (int): The maximum number of requests allowed in a single burst. Defaults to 1.
            parent (AsyncRateLimiter | None): Parent limiter whose quota is shared with this one.
            clock (Clock): The function used to get the current time. Defaults to time.monotonic.
            sleeper (Sleeper): The async function used for sleeping. Defaults to asyncio.sleep.

        Raises:
            ValueError: If requests_per_minute is not greater than zero or burst is less than 1.
        """
        # Validate configuration parameters before deriving scheduling state.
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be > 0")
        if burst < 1:
            raise ValueError("burst must be >= 1")

        # Derived scheduling constants.
        self._interval = 60.0 / requests_per_minute
        self._tolerance = (burst - 1) * self._interval

        # Hierarchical and timing dependencies.
        self._parent = parent
        self._clock = clock
        self._sleeper = sleeper

        # Mutable scheduling state.
        self._next_allowed_time = float("-inf")
        self._cooldown_until = float("-inf")

    @property
    def interval_seconds(self) -> float:
        """
        Return the minimum interval between permitted requests.

        Returns:
            float: The interval in seconds derived from requests per minute.
        """
        return self._interval

    def _cooldown_deadline(self) -> float:
        """
        Return the absolute time at which this limiter's cooldown ends.

        The deadline covers the whole ancestor chain, so a parent's
        cooldown also holds this limiter back.

        Returns:
            float: The latest (largest) cooldown deadline in the chain, or
            negative infinity when no cooldown is active.
        """
        inherited = self._parent._cooldown_deadline() if self._parent is not None else float("-inf")
        return max(self._cooldown_until, inherited)

    def _earliest_start(self) -> float:
        """
        Return the earliest time a new request may start.

        Returns:
            float: The earliest permissible start time.
        """
        own = max(self._next_allowed_time - self._tolerance, self._cooldown_until)
        return max(own, self._parent._earliest_start()) if self._parent is not None else own

    def _commit(self, now: float) -> None:
        """
        Advance the schedule for an acquisition at the supplied time.

        The same acquisition is committed recursively to every parent.

        Args:
            now (float): Time at which the acquisition is permitted to start.
        """
        self._next_allowed_time = max(self._next_allowed_time, now) + self._interval
        if self._parent is not None:
            self._parent._commit(now)

    def pause_for(self, seconds: float, *, propagate: bool = False) -> None:
        """
        Pause the limiter for a given number of seconds.

        Args:
            seconds (float): The number of seconds to pause the limiter.
            propagate (bool): Whether to apply the cooldown recursively to parent limiters.
        """
        if seconds <= 0:
            return
        self._cooldown_until = max(self._cooldown_until, self._clock() + seconds)
        if propagate and self._parent is not None:
            self._parent.pause_for(seconds, propagate=True)

    def cooldown_remaining(self) -> float:
        """
        Returns the time remaining until the current cooldown expires.

        Returns:
            float: Seconds remaining in cooldown, or 0.0 if no active cooldown.
        """
        return max(0.0, self._cooldown_deadline() - self._clock())

    async def wait_for_cooldown(self) -> None:
        """
        Asynchronously wait until the cooldown period has elapsed.
        """
        while (remaining := self.cooldown_remaining()) > 0:
            await self._sleeper(remaining)

    async def acquire(self) -> float:
        """
        Asynchronously wait until a request can start, then commit it.

        Waits until the earliest start time is no later than the current time,
        records the request via `_commit`, and returns the total time
        spent waiting.

        Returns:
            float: The number of seconds waited before the request was
                permitted to start.
        """
        # Record the attempt start time for wait-duration calculation.
        waited_from = self._clock()

        # Loop until the earliest permissible time has arrived.
        while True:
            now = self._clock()

            # The operation is allowed once the current time reaches or passes
            # the later of the burst window start or the current manual cooldown deadline.
            earliest = self._earliest_start()
            if earliest <= now:
                # Update the next allowed time slot based on the current request.
                self._commit(now)
                return now - waited_from

            # Sleep until the earliest possible time to proceed.
            await self._sleeper(earliest - now)
