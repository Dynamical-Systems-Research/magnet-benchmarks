"""ITS-90 Type K conversion for the two simulated instruments."""

import math

# NIST Monograph 175 ITS-90 Type K reference polynomial (0 to 1372 C, mV)
_TYPE_K_COEFFS = (
    -0.176004136860e-01,
    0.389212049750e-01,
    0.185587700320e-04,
    -0.994575928740e-07,
    0.318409457190e-09,
    -0.560728448890e-12,
    0.560750590590e-15,
    -0.320207200030e-18,
    0.971511471520e-22,
    -0.121047212750e-25,
)


def type_k_mV(temp_C: float) -> float:
    """ITS-90 Type K thermoelectric voltage (mV) for temp_C in [-200, 1372]."""
    if temp_C < 0:
        # ITS-90 negative-temperature branch, needed even for ice-point offsets.
        coeff = (
            0.0,
            0.394501280250e-1,
            0.236223735980e-4,
            -0.328589067840e-6,
            -0.499048287770e-8,
            -0.675090591730e-10,
            -0.574103274280e-12,
            -0.310888728940e-14,
            -0.104516093650e-16,
            -0.198892668780e-19,
            -0.163226974860e-22,
        )
        return sum(c * temp_C**i for i, c in enumerate(coeff))
    series = sum(c * (temp_C**i) for i, c in enumerate(_TYPE_K_COEFFS))
    return series + 0.118597600000 * math.exp(-0.118343200000e-03 * (temp_C - 126.9686) ** 2)


def type_k_C(millivolts: float) -> float:
    """Inverse ITS-90 Type K function via bisection."""
    low, high = -200.0, 1372.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        if type_k_mV(mid) < millivolts:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)
