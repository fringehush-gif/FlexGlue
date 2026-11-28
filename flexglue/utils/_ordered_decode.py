"""Ordered bounded CPU loading, no pixel/model policy.

Uses two CPU workers and at most two pending reads. A caller retaining its
previous item while advancing can transiently keep four decoded items alive.
Close the context on early exit so pending work is cancelled and workers joined.
"""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager


@contextmanager
def ordered_decode(rows, loader, *, enabled):
    """Yield (row, loaded) in order; loader alone executes in CPU threads.

    Failures surface at their original ordinal. Already-running successor
    reads may finish during shutdown; no new work is submitted after failure.
    Worker startup, initial reads and join occur inside this context.
    """
    if not enabled:

        def serial():
            for row in rows:
                yield row, loader(row)

        iterator = serial()
        try:
            yield iterator
        finally:
            iterator.close()
        return
    executor = ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="flex-ordered-decode"
    )
    pending = deque()
    source = iter(rows)

    def submit():
        nonlocal source
        if source is None:
            return
        try:
            row = next(source)
        except StopIteration:
            source = None
            return
        except Exception as error:
            source = None
            row, future = None, Future()
            # Report source failures through the same ordered result path.
            future.set_exception(error)
        else:
            future = executor.submit(loader, row)
        pending.append((row, future))
        del future  # Source exceptions keep this frame in their traceback.

    def receive():
        row, future = pending.popleft()
        try:
            value = future.result()
        finally:
            del future  # A failed Future must not own its traceback's frame.
        submit()
        return row, value

    def ordered():
        submit()
        submit()
        while pending:
            yield receive()

    iterator = ordered()
    try:
        yield iterator
    finally:
        iterator.close()
        for _, future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        pending.clear()
