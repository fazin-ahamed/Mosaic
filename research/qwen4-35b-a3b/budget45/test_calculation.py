"""Run with the same guarded Python environment as live.py."""
import unittest
from calculation import calculate


class CalculationTests(unittest.TestCase):
    def test_loop_control(self):
        self.assertEqual(calculate("""
answer = 0
for group in range(2):
    for x in range(6):
        if x < 3:
            if x == 1:
                continue
        else:
            break
        answer += x
    answer += 10
"""), '24')

    def test_numeric_displays(self):
        self.assertEqual(calculate("""
v = 9/4
print(f"after {2} minutes: {12} L")
print(f"remaining: {7} L at 25 L/min")
print(f"Time: {v} min = {float(v)} min")
"""), '9/4')
        self.assertEqual(calculate('print(f"Speed: {12/5} km/h")'), '12/5')
        self.assertEqual(calculate('print(f"Volume: {10} L")'), '10')
        self.assertEqual(calculate('answer=7\nprint(f"{2} out of {9}")'), '7')

    def test_numbers(self):
        for text,want in [
            ('answer = (4/3 - 1/3) / 7', '1/7'),
            ('answer=0.1 + 0.2', '3/10'),
            ('n=3\nprint(f"Count: {n}")\nprint(f"Ratio = {n/6}")', '1/2'),
            ('print(f"Total: {4}, kept: {2}")\nanswer=2/4', '1/2'),
            ('answer=sum(any(x>0 for x in row) for row in [(2,0),(0,0)])', '1'),
            ('answer=sum(all(x>0 for x in row) for row in [(2,0),(3,2)])', '1'),
            ('from fractions import Fraction\nprint(f"{Fraction(2, 14)}")', '1/7'),
            ('answer=sum((x%2==0) ^ (x%3==0) for x in range(6))', '3'),
            ('answer=(10 & 6) | 4', '6'),
            ("answer=sum(p.startswith('A') for p in ['Ab','aa','Az'])", '2'),
            ("xs={'a','b'}\nanswer=sum(x in xs for x in 'cabba')", '4'),
            ('answer=sum(1 for i in range(25000) if i%5==0)', '5000'),
            ('from math import ceil, comb\nprint(ceil(comb(6,3)/3))', '7'),
            ('from fractions import Fraction as F\nanswer=F(4,8)\nprint(0)', '1/2'),
            ('import itertools as it\nanswer=sum(1 for x,y in it.product(range(4),repeat=2) if x<y)', '6'),
            ("from itertools import product\nanswer=sum(p.count('A')==1 for p in product('AB', repeat=4))", '4'),
            ('from itertools import count\nprint(next(y for y in count(2) if y*y>=40))', '7'),
            ('a,b=2,3\nfor i in range(3):\n    a+=b\nprint(a)', '11'),
            ('def n(pred):\n    return sum(1 for j in range(9) if pred(j))\nanswer=n(lambda x: x%3==0)', '3')]:
            with self.subTest(text=text):
                self.assertEqual(calculate(text),want)

    def test_fail_closed(self):
        for source in [
            'continue\nanswer=1', 'if True:\n    break\nanswer=2',
            'from itertools import count\nfor n in count():\n    continue\nanswer=1',
            'print(f"Time: {3} min = {4} min")', 'print(f"Time: {3} min = {3} h")',
            'print(f"Value: {1} + {2}")', 'print(f"Speed: {3} km/h at 9 am")',
            'answer=5\nprint(f"Time: {open(1)} min")',
            'print(f"A: {1}, B: {2}")', 'print(f"A: {1}, B: {2:10000000}")',
            'from itertools import count\nanswer=any(i<0 for i in count())',
            'print(f"{1}/{2}")', 'print(f"1 - {2}")', 'print(f"{3:9999999}")',
            'print(f"{(1).__class__}")', 'print(f"{2!r}")', 'print(f"{3} percent")',
            'answer=f"{1+1}"', 'print(f"{2**1000000}")',
            "open('data')", "import os\nanswer=2", "answer=().__class__", "answer=eval('2')",
            'from math import __dict__', 'while True: pass', 'answer=3/0', 'print([])',
            'answer=2**(2**60)', "answer=len('x'*10**9)", 'from math import factorial\nanswer=factorial(10**8)',
            'import itertools\nanswer=next(itertools.product([0],repeat=1000000000))',
            'from itertools import count\nanswer=sum(count())', 'answer=1 in range(2**100)',
            'answer=1\nthis is unfinished +', 'answer=1\nimport sys', 'answer=2**128*2**128*2**128*2**128']:
            with self.subTest(text=source),self.assertRaises(ValueError):
                calculate(source)


if __name__=='__main__':
    unittest.main()
