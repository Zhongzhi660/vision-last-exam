"""Compare the full gripper log with exact decimal boundary tests."""

from decimal import Decimal
from fractions import Fraction
from jsonio import run

SCALARS = {
    "close_s": Fraction(11, 50),
    "open_s": Fraction(11, 50),
    "gap_mm": 5,
    "peak_z_mm": 25,
}
POINTS = ("at_close_mm", "at_open_mm")


def number(value):
    if type(value) not in (int, Decimal):
        raise ValueError("JSON number required")
    d = Decimal(value)
    if not d.is_finite():
        raise ValueError("nonfinite")
    _, digits, exponent = d.as_tuple()
    if len(digits) > 100 or abs(exponent) > 200:
        raise ValueError("precision or exponent")
    return Fraction(d)


def grade(obj, truth):
    if type(obj) is not dict or obj.keys() != truth.keys():
        return False
    for name, expected in truth.items():
        rows = obj[name]
        if type(rows) is not list or len(rows) != len(expected):
            return False
        for row, ref in zip(rows, expected, strict=True):
            if type(row) is not dict or row.keys() != ref.keys():
                return False
            for field, bound in SCALARS.items():
                if abs(number(row[field]) - number(ref[field])) > bound:
                    return False
            for field in POINTS:
                p = row[field]
                if type(p) is not list or len(p) != 3:
                    return False
                if (
                    sum(
                        (number(a) - number(b)) ** 2
                        for a, b in zip(p, ref[field], strict=True)
                    )
                    > 55**2
                ):
                    return False
    return True


if __name__ == "__main__":
    run(grade)
