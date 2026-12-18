"""
Most of the code in this file is copied from gym==0.17.2
"""
import hashlib
import os
import struct
import uuid
from typing import Optional

import numpy as np


def get_np_random(seed=None, return_seed=False):
    """
    Create a numpy.random.RandomState from a seed
    Args:
        seed: None, or a non-negative int or NumPy integer. Any other value raises ValueError. With None, a random
            seed is drawn from the operating system.
        return_seed: if True, also return the seed that was used

    Returns: the random number generator, or (random number generator, seed) if return_seed is True

    """
    if isinstance(seed, np.integer):
        seed = int(seed)
    if seed is not None and not (isinstance(seed, int) and 0 <= seed):
        raise ValueError('Seed must be a non-negative integer or omitted, not {}'.format(seed))

    seed = create_seed(seed)

    rng = np.random.RandomState()

    rng.seed(_int_list_from_bigint(hash_seed(seed)))

    if return_seed:
        return rng, seed
    else:
        return rng


def hash_seed(seed=None, max_bytes=8):
    """Any given evaluation is likely to have many PRNG's active at
    once. (Most commonly, because the environment is running in
    multiple processes.) There's literature indicating that having
    linear correlations between seeds of multiple PRNG's can correlate
    the outputs:

    http://blogs.unity3d.com/2015/01/07/a-primer-on-repeatable-random-numbers/
    http://stackoverflow.com/questions/1554958/how-different-do-random-seeds-need-to-be
    http://dl.acm.org/citation.cfm?id=1276928

    Thus, for sanity we hash the seeds before using them. (This scheme
    is likely not crypto-strength, but it should be good enough to get
    rid of simple correlations.)

    Args:
        seed (Optional[int]): None seeds from an operating system specific randomness source.
        max_bytes: Maximum number of bytes to use in the hashed seed.
    """
    if seed is None:
        seed = create_seed(max_bytes=max_bytes)
    hash = hashlib.sha512(str(seed).encode('utf8')).digest()
    return _bigint_from_bytes(hash[:max_bytes])


def create_seed(a=None, max_bytes=8):
    """Create an integer seed that fits in max_bytes bytes.

    Args:
        a (Optional[int, str]): None seeds from an operating system specific randomness source. A str is encoded
            as UTF-8, its SHA-512 digest is appended, and the first max_bytes bytes of the result become the seed.
            Two strings that share their first max_bytes bytes therefore give the same seed. An int or a NumPy
            integer is reduced modulo 2 ** (8 * max_bytes). Any other type raises TypeError.
        max_bytes: Maximum number of bytes to use in the seed.
    """
    # Adapted from https://svn.python.org/projects/python/tags/r32/Lib/random.py
    if a is None:
        a = _bigint_from_bytes(os.urandom(max_bytes))
    elif isinstance(a, str):
        a = a.encode('utf8')
        a += hashlib.sha512(a).digest()
        a = _bigint_from_bytes(a[:max_bytes])
    elif isinstance(a, int):
        a = a % 2**(8 * max_bytes)
    elif isinstance(a, np.integer):
        a = int(a) % 2**(8 * max_bytes)
    else:
        raise TypeError('Invalid type for seed: {} ({})'.format(type(a), a))

    return a


def _bigint_from_bytes(bytes):
    sizeof_int = 4
    padding = sizeof_int - len(bytes) % sizeof_int
    bytes += b'\0' * padding
    int_count = int(len(bytes) / sizeof_int)
    unpacked = struct.unpack("{}I".format(int_count), bytes)
    accum = 0
    for i, val in enumerate(unpacked):
        accum += 2**(sizeof_int * 8 * i) * val
    return accum


def _int_list_from_bigint(bigint):
    # Special case 0
    if bigint < 0:
        raise ValueError('Seed must be non-negative, not {}'.format(bigint))
    elif bigint == 0:
        return [0]

    ints = []
    while bigint > 0:
        bigint, mod = divmod(bigint, 2**32)
        ints.append(mod)
    return ints


def random_string(prefix=None):
    ret = str(uuid.uuid4())
    if prefix is not None:
        ret = "{}-{}".format(prefix, ret)
    return ret
