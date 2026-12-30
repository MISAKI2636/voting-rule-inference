"""Arithmetic checks of paper Eq. 19 and section 5.2; not a statistical refit."""
from math import exp
icc=.136/(.136+1.0867)
hr=exp(-1.68)
assert round(icc*100,1)==11.1
assert .18<hr<.19
print(f'ICC={icc:.8f} ({icc*100:.4f}%); exp(-1.68)={hr:.8f}')
print('The paper approximates HR as 0.18. Its 14.92% improvement lacks a baseline definition.')
