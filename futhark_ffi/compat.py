from functools import wraps

from futhark_ffi import Futhark


class Gettable:
    def __init__(self, fh, futdata):
        self.fh = fh
        self.futdata = futdata

    def get(self):
        return self.fh.from_futhark(self.futdata)


def _unwrap(arg):
    "Replace Gettables by their Futhark values, also inside tuples."
    if isinstance(arg, Gettable):
        return arg.futdata
    if isinstance(arg, (tuple, list)):
        return type(arg)(_unwrap(x) for x in arg)
    return arg

class FutharkCompat(Futhark):
    """
    A subclass that wraps all arrays in
    a class with a `get` method.
    For compatibility with PyOpenCL
    """

    def make_wrapper(self, name, ep):
        wrapper = Futhark.make_wrapper(self, name, ep)

        def wrap(r):
            return Gettable(self, r) if isinstance(r, self.ffi.CData) else r

        @wraps(wrapper)
        def subwrapper(*args):
            res = wrapper(*[_unwrap(arg) for arg in args])
            if isinstance(res, tuple):
                return tuple(wrap(r) for r in res)
            return wrap(res)

        return subwrapper
