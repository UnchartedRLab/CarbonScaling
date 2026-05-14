import numpy as np
from math import gcd
from itertools import product
from bisect import bisect_left
from sympy import divisors as sympy_divisors
from functools import lru_cache

KI = 1024
MI = 1024 * 1024
GI = 1024 * 1024 * 1024
TENSOR_CORE_CHUNK_SIZE = 8
SECONDS_IN_YEAR = 3.154e7
RUN_DURATION_YEARS = 0.25
D_MODEL_MIN = 12288
D_MODEL_MAX = D_MODEL_MIN * 128


ROUNDING_LIST = sorted([f * 2**i for (f, i) in product(range(1, 11, 2), range(60))])


def to_np_array(variable, dtype):
    if not isinstance(variable, np.ndarray):
        return np.asarray([variable], dtype=dtype)
    else:
        return variable


@lru_cache(maxsize=None)
def divisors(N: int) -> list[int]:
    """
    Return a list of the divisors of N. We wrap calls to
    the sympy divisors function this way so the outputs
    get cached by lru_cache.
    """
    return list(sympy_divisors(N))


@lru_cache(maxsize=None)
def factorizations(
    N: int, count: int, div_constraints: tuple[int] | None = None
) -> list[list[int]]:
    """
    Return all possible ordered factorizations of N into
    count terms such that the ith factor divides
    div_constraints[i].
    """
    if div_constraints != None:
        assert count == len(div_constraints)

    if count == 0:
        if N == 1:
            return [[]]
        else:
            return []
    else:
        result = []

        if div_constraints == None:
            for d in divisors(N):
                f = factorizations(N // d, count - 1)
                for L in f:
                    result.append([d] + L)
        else:
            for d in divisors(gcd(N, div_constraints[0])):
                f = factorizations(N // d, count - 1, div_constraints[1:])
                for L in f:
                    result.append([d] + L)

        return result


def closest(myList, myNumber):
    """
    Assumes myList is sorted. Returns closest value to myNumber.
    If two numbers are equally close, return the smallest number.
    credit to lauritz v. thaulow of stackoverflow for the
    implementation
    """
    assert len(myList) > 0
    pos = bisect_left(myList, myNumber)
    if pos == 0:
        return myList[0]
    if pos == len(myList):
        return myList[-1]
    before = myList[pos - 1]
    after = myList[pos]
    if after - myNumber < myNumber - before:
        return after
    else:
        return before