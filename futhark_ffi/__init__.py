import json
import os
from functools import partial

import numpy as np

from futhark_ffi.build import ctype_of, scalar_types


def _is_scalar(type_name):
    return type_name in scalar_types


def _manifest_path(mod):
    """
    The manifest belonging to a module built by build_futhark_ffi:
    for module `_foo` this is `foo.json` in the same directory.
    """
    modname = mod.__name__.rsplit('.', 1)[-1]
    if modname.startswith('_'):
        modname = modname[1:]
    return os.path.join(os.path.dirname(os.path.abspath(mod.__file__)),
                        modname + '.json')


def _is_tuple(info):
    "Is this manifest type a tuple (a record with fields 0..n-1)?"
    if info['kind'] != 'opaque' or 'record' not in info:
        return False
    names = [f['name'] for f in info['record']['fields']]
    return names == [str(i) for i in range(len(names))]


class Futhark:
    """
    A CFFI wrapper for the Futhark C API.
    Takes a CFFI-generated module built by build_futhark_ffi.
    The API is derived from the manifest produced by `futhark --library`.
    It is read from `foo.json` next to the module `_foo`.
    Entrypoints return arrays as raw C types.
    Use `from_futhark` to convert to Numpy arrays.
    """
    def __init__(self, mod, interactive=False, device=None, platform=None,
                 profiling=False, tuning=None, cache_file_path=None):
        self.lib = mod.lib
        self.ffi = mod.ffi
        with open(_manifest_path(mod)) as f:
            self.manifest = json.load(f)
        self.backend = self.manifest['backend']
        self.types = self.manifest['types']
        self.entry_points = self.manifest['entry_points']
        self._ctype_names = {self.ffi.typeof(info['ctype']): name
                             for name, info in self.types.items()}

        conf = self.lib.futhark_context_config_new()
        self.conf = conf

        if device:
            self._backend_fn('futhark_context_config_set_device')(conf, device.encode('ascii'))

        if platform:
            self._backend_fn('futhark_context_config_set_platform')(conf, platform.encode('ascii'))

        if interactive:
            self._backend_fn('futhark_context_config_select_device_interactively')(conf)

        if profiling:
            self.lib.futhark_context_config_set_profiling(conf, 1)

        if tuning:
            for (k, v) in tuning.items():
                if self.lib.futhark_context_config_set_tuning_param(conf, k.encode('ascii'), v) != 0:
                    raise ValueError('Unknown tuning parameter: %s' % k)

        if cache_file_path:
            self.lib.futhark_context_config_set_cache_file(conf, cache_file_path.encode('ascii'))

        lib = self.lib

        def free_ctx(ctx):
            lib.futhark_context_free(ctx)
            lib.futhark_context_config_free(conf)

        self.ctx = self.ffi.gc(self.lib.futhark_context_new(conf), free_ctx)

        errptr = self.lib.futhark_context_get_error(self.ctx)
        if errptr:
            raise ValueError(self._get_string(errptr))

        for name, ep in self.entry_points.items():
            setattr(self, name, self.make_wrapper(name, ep))

        for name, info in self.types.items():
            if info['kind'] == 'opaque' and name.isidentifier():
                setattr(self, 'store_' + name, self.store)
                setattr(self, 'restore_' + name, partial(self.restore, name))

    def _backend_fn(self, fname):
        if not hasattr(self.lib, fname):
            raise ValueError('%s not supported by the %s backend' % (fname, self.backend))
        return getattr(self.lib, fname)

    def _errorcheck(self, err):
        if err != 0:
            raise ValueError(self._get_string(self.lib.futhark_context_get_error(self.ctx)))

    def _get_string(self, ptr):
        string = self.ffi.string(ptr).decode()
        self.lib.free(ptr)
        return string

    def _op(self, type_name, op):
        "The C function implementing the given operation on a type."
        return getattr(self.lib, self.types[type_name]['ops'][op])

    def _managed(self, type_name, ptr):
        "Attach the free function of the given type to a C value."
        return self.ffi.gc(ptr, partial(self._op(type_name, 'free'), self.ctx))

    def _elem_ptr(self, elemtype, ptr):
        "Cast a pointer to point to array elements of the given type."
        return self.ffi.cast(scalar_types[elemtype].ctype + ' *', ptr)

    def type_of(self, data):
        "The Futhark type name of a Futhark value."
        try:
            return self._ctype_names[self.ffi.typeof(data)]
        except (KeyError, TypeError):
            raise TypeError('Not a Futhark value: %r' % (data,))

    def to_futhark(self, type_name, data):
        "Convert a Python or Numpy value to a value of the given Futhark type."
        if _is_scalar(type_name):
            if type_name == 'f16':
                return int(np.float16(data).view(np.uint16))
            return data
        info = self.types[type_name]
        if isinstance(data, self.ffi.CData):
            if self.type_of(data) != type_name:
                raise TypeError('Expected value of type %s, got %s' %
                                (type_name, self.type_of(data)))
            return data
        if _is_tuple(info) and isinstance(data, (tuple, list)):
            return self._pack_tuple(type_name, data)
        if info['kind'] != 'array':
            raise TypeError('Values of opaque type %s cannot be constructed from %r' %
                            (type_name, type(data)))
        data = np.asarray(data)
        if data.ndim != info['rank']:
            raise ValueError('Expected array of rank %d, got rank %d' %
                             (info['rank'], data.ndim))
        et = info['elemtype']
        datat = np.ascontiguousarray(data, dtype=scalar_types[et].dtype)
        res = self._op(type_name, 'new')(
            self.ctx, self._elem_ptr(et, self.ffi.from_buffer(datat)), *datat.shape)
        if res == self.ffi.NULL:
            self._errorcheck(1)
        return self._managed(type_name, res)

    def _pack_tuple(self, type_name, data):
        "Construct a Futhark tuple from a Python tuple, converting each element."
        record = self.types[type_name]['record']
        fields = record['fields']
        if len(data) != len(fields):
            raise ValueError('Expected tuple of %d elements for type %s, got %d' %
                             (len(fields), type_name, len(data)))
        # Keep the converted elements alive until the tuple has been built.
        elems = [self.to_futhark(f['type'], x) for f, x in zip(fields, data)]
        out = self._new_out(type_name)
        self._errorcheck(getattr(self.lib, record['new'])(self.ctx, out, *elems))
        return self._managed(type_name, out[0])

    def _from_futhark(self, data):
        type_name = self.type_of(data)
        info = self.types[type_name]
        if info['kind'] != 'array':
            raise TypeError('Cannot convert value of opaque type %s to Numpy' % type_name)
        cshape = self._op(type_name, 'shape')(self.ctx, data)
        shape = [cshape[i] for i in range(info['rank'])]
        et = info['elemtype']
        result = np.zeros(shape, dtype=scalar_types[et].dtype)
        self._errorcheck(self._op(type_name, 'values')(
            self.ctx, data, self._elem_ptr(et, result.ctypes.data)))
        return result

    def from_futhark(self, *dargs):
        """
        Converts any number of Futhark arrays to Numpy arrays.
        Syncs initially and again at the end.
        """
        self._errorcheck(self.lib.futhark_context_sync(self.ctx))
        out = [self._from_futhark(d) for d in dargs]
        self._errorcheck(self.lib.futhark_context_sync(self.ctx))
        if len(out) == 1:
            return out[0]
        else:
            return tuple(out)

    def _new_out(self, type_name):
        "Allocate an output location for a value of the given type."
        return self.ffi.new(ctype_of(self.manifest, type_name) + ' *')

    def _read_scalar(self, type_name, out):
        "Read a scalar from an output location. Only valid after a sync."
        if type_name == 'f16':
            return np.uint16(out[0]).view(np.float16)
        return out[0]

    def _read_outs(self, outs):
        """
        Read values from (type, output location) pairs. Non-scalar values
        are taken ownership of immediately, so that they are freed even if
        the sync fails. Scalar values may only be read after
        synchronisation, so we sync if there are any.
        """
        results = [out if _is_scalar(t) else self._managed(t, out[0])
                   for t, out in outs]
        if any(_is_scalar(t) for t, _ in outs):
            self._errorcheck(self.lib.futhark_context_sync(self.ctx))
        return [self._read_scalar(t, r) if _is_scalar(t) else r
                for (t, _), r in zip(outs, results)]

    def _project_tuple(self, type_name, value):
        "Project the elements of a Futhark tuple into output locations."
        outs = []
        for f in self.types[type_name]['record']['fields']:
            out = self._new_out(f['type'])
            self._errorcheck(getattr(self.lib, f['project'])(self.ctx, out, value))
            outs.append((f['type'], out))
        return outs

    def make_wrapper(self, name, ep):
        "Construct a Python function calling the given entry point."
        cfun = getattr(self.lib, ep['cfun'])
        in_types = [inp['type'] for inp in ep['inputs']]
        out_type = ep['output']['type']
        unpack = out_type in self.types and _is_tuple(self.types[out_type])

        def wrapper(*args):
            if len(args) != len(in_types):
                raise TypeError('%s() takes %d arguments (%d given)' %
                                (name, len(in_types), len(args)))
            in_args = [self.to_futhark(t, a) for t, a in zip(in_types, args)]
            out = self._new_out(out_type)
            self._errorcheck(cfun(self.ctx, out, *in_args))
            if unpack:
                tup = self._managed(out_type, out[0])
                return tuple(self._read_outs(self._project_tuple(out_type, tup)))
            return self._read_outs([(out_type, out)])[0]

        wrapper.__name__ = name
        wrapper.__doc__ = ep.get('doc')
        return wrapper

    def store(self, value):
        "Serialise an opaque Futhark value to a byte buffer."
        store = self._op(self.type_of(value), 'store')
        bytes_ptr_ptr = self.ffi.new('void **', self.ffi.NULL)
        size_ptr = self.ffi.new('size_t *')
        self._errorcheck(store(self.ctx, value, bytes_ptr_ptr, size_ptr))
        bytes_ptr = self.ffi.gc(bytes_ptr_ptr[0], self.lib.free)
        return self.ffi.buffer(bytes_ptr, size_ptr[0])

    def restore(self, type_name, buffer):
        "Restore an opaque Futhark value of the given type from a byte buffer."
        res = self._op(type_name, 'restore')(self.ctx, self.ffi.from_buffer(buffer))
        if res == self.ffi.NULL:
            raise ValueError('failed to restore value from buffer')
        return self._managed(type_name, res)

    def pause_profiling(self):
        self.lib.futhark_context_pause_profiling(self.ctx)

    def unpause_profiling(self):
        self.lib.futhark_context_unpause_profiling(self.ctx)

    def report(self):
        return self._get_string(self.lib.futhark_context_report(self.ctx))
