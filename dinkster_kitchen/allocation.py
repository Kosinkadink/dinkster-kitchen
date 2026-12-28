import contextlib
from contextvars import ContextVar

_context = ContextVar("allocation_context", default=None)


# Some Kitchen APIs do their own internal allocations. These persist outside
# the scope of the Kitchen call in question, so register them with Comfy for
# general management.
def set_allocation_context(context):
    """Set the current execution's allocation manager, or clear it with None."""
    _context.set(context)


@contextlib.contextmanager
def use_allocation_context(context):
    """Temporarily override the manager used for internal allocations."""
    token = _context.set(context)
    try:
        yield
    finally:
        _context.reset(token)


def allocation_context():
    context = _context.get()
    return contextlib.nullcontext() if context is None else context
