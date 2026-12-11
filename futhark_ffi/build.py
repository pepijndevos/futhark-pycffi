"""Build a CFFI module from a Futhark library compiled with --library.

All type and function information is taken from the JSON manifest produced by
the Futhark compiler. CFFI can only call a C function once it has been given
that function's prototype, and since the manifest does not directly contain the
prototypes, we have to construct them here.
"""

import json
import sys
from collections import namedtuple

import numpy as np
from cffi import FFI

# For each Futhark scalar type, the C type used by the Futhark C API and
# the corresponding Numpy dtype. Note that f16 is passed as its bit
# pattern in C.
Scalar = namedtuple('Scalar', ['ctype', 'dtype'])
scalar_types = {
    'i8': Scalar('int8_t', np.int8),
    'i16': Scalar('int16_t', np.int16),
    'i32': Scalar('int32_t', np.int32),
    'i64': Scalar('int64_t', np.int64),
    'u8': Scalar('uint8_t', np.uint8),
    'u16': Scalar('uint16_t', np.uint16),
    'u32': Scalar('uint32_t', np.uint32),
    'u64': Scalar('uint64_t', np.uint64),
    'f16': Scalar('uint16_t', np.float16),
    'f32': Scalar('float', np.float32),
    'f64': Scalar('double', np.float64),
    'bool': Scalar('bool', np.bool_),
}

# The part of the C API that is not described by the manifest, as it
# is the same for every program.
core_api = '''
struct futhark_context_config;
struct futhark_context;
struct futhark_context_config *futhark_context_config_new(void);
void futhark_context_config_free(struct futhark_context_config *cfg);
int futhark_context_config_set_tuning_param(struct futhark_context_config *cfg, const char *param_name, size_t new_value);
void futhark_context_config_set_debugging(struct futhark_context_config *cfg, int flag);
void futhark_context_config_set_profiling(struct futhark_context_config *cfg, int flag);
void futhark_context_config_set_logging(struct futhark_context_config *cfg, int flag);
void futhark_context_config_set_cache_file(struct futhark_context_config *cfg, const char *f);
struct futhark_context *futhark_context_new(struct futhark_context_config *cfg);
void futhark_context_free(struct futhark_context *ctx);
int futhark_context_sync(struct futhark_context *ctx);
char *futhark_context_get_error(struct futhark_context *ctx);
void futhark_context_pause_profiling(struct futhark_context *ctx);
void futhark_context_unpause_profiling(struct futhark_context *ctx);
char *futhark_context_report(struct futhark_context *ctx);
int futhark_context_clear_caches(struct futhark_context *ctx);
void free(void *ptr);
'''

# Backend-specific parts of the C API.
gpu_api = '''
void futhark_context_config_set_device(struct futhark_context_config *cfg, const char *s);
'''

multicore_api = '''
void futhark_context_config_set_num_threads(struct futhark_context_config *cfg, int n);
'''

backend_api = {
    'opencl': gpu_api + '''
void futhark_context_config_set_platform(struct futhark_context_config *cfg, const char *s);
void futhark_context_config_select_device_interactively(struct futhark_context_config *cfg);
''',
    'cuda': gpu_api,
    'hip': gpu_api,
    'multicore': multicore_api,
    'ispc': multicore_api,
}

CTX = 'struct futhark_context *ctx'


def ctype_of(manifest, t):
    "The C type used for values of the given Futhark type."
    if t in scalar_types:
        return scalar_types[t].ctype
    return manifest['types'][t]['ctype']


def struct_decl(ctype):
    "Forward declaration of the struct that a pointer ctype points to."
    return ctype[:-1].strip() + ';'


def in_params(manifest, types, name):
    "Input parameters of the given Futhark types, named name0, name1, ..."
    return ''.join(', const %s %s%d' % (ctype_of(manifest, t), name, i)
                   for i, t in enumerate(types))


def type_cdefs(manifest, info):
    ctx = CTX
    ct = info['ctype']
    ops = info['ops']
    decls = [struct_decl(ct)]
    decls.append('int %s(%s, %s obj);' % (ops['free'], ctx, ct))
    if info['kind'] == 'array':
        et = scalar_types[info['elemtype']].ctype
        dims = ', '.join('int64_t dim%d' % i for i in range(info['rank']))
        decls.append('%s %s(%s, const %s *data, %s);' % (ct, ops['new'], ctx, et, dims))
        decls.append('int %s(%s, %s arr, %s *data);' % (ops['values'], ctx, ct, et))
        decls.append('const int64_t *%s(%s, %s arr);' % (ops['shape'], ctx, ct))
    elif info['kind'] == 'opaque':
        decls.append('int %s(%s, const %s obj, void **p, size_t *n);' % (ops['store'], ctx, ct))
        decls.append('%s %s(%s, const void *p);' % (ct, ops['restore'], ctx))
        if 'record' in info:
            fields = info['record']['fields']
            decls.append('int %s(%s, %s *out%s);' %
                         (info['record']['new'], ctx, ct,
                          in_params(manifest, [f['type'] for f in fields], 'f')))
            for f in fields:
                decls.append('int %s(%s, %s *out, const %s obj);' %
                             (f['project'], ctx, ctype_of(manifest, f['type']), ct))
    return decls


def entry_cdef(manifest, info):
    return 'int %s(%s, %s *out%s);' % \
        (info['cfun'], CTX, ctype_of(manifest, info['output']['type']),
         in_params(manifest, [inp['type'] for inp in info['inputs']], 'in'))


def manifest_cdefs(manifest):
    "C declarations for the API described by the manifest."
    decls = [core_api, backend_api.get(manifest['backend'], '')]
    for info in manifest['types'].values():
        decls += type_cdefs(manifest, info)
    for info in manifest['entry_points'].values():
        decls.append(entry_cdef(manifest, info))
    return '\n'.join(decls)


def build(input_name, output_name):
    ffibuilder = FFI()

    source_file = input_name + '.c'
    manifest_file = input_name + '.json'

    with open(manifest_file) as f:
        manifest = json.load(f)

    output_name_lst = output_name.split("/")
    output_name_lst[-1] = "_" + output_name_lst[-1]
    output_name = ".".join(output_name_lst)

    backend = manifest['backend']

    print('Detected platform: ' + sys.platform)
    print('Detected backend:  ' + backend)

    libraries = ['m']
    extra_compile_args = ['-std=c99']
    if backend == 'opencl':
        if sys.platform == 'darwin':
            extra_compile_args += ['-framework', 'OpenCL']
        else:
            libraries += ['OpenCL']
    elif backend == 'cuda':
        libraries += ['cuda', 'cudart', 'nvrtc']
    elif backend == 'hip':
        libraries += ['hiprtc', 'amdhip64']
    elif backend == 'multicore':
        extra_compile_args += ['-pthread']

    with open(source_file) as source:
        ffibuilder.set_source(output_name,
                              source.read(),
                              libraries=libraries,
                              extra_compile_args=extra_compile_args)

    ffibuilder.cdef(manifest_cdefs(manifest))

    return ffibuilder


def main():
    name = sys.argv[1]
    ffi = build(name, name)
    ffi.compile()


if __name__ == '__main__':
    main()
