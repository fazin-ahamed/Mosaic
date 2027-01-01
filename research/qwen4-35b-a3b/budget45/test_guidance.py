"""Unit checks for the public prompt modes, without loading the model."""
import unittest
from guidance import instruction_for


class GuidanceTests(unittest.TestCase):
    def test_probability(self):
        for q in ('Draw without replacement. Conditional PROBABILITY?', 'compare two probabilities without replacement'):
            self.assertIn('complete outcomes', instruction_for('math',q))
        self.assertNotIn('complete outcomes', instruction_for('math','Probability with replacement'))
        self.assertNotIn('complete outcomes', instruction_for('math','What is the total cost?'))

    def test_modes(self):
        self.assertIn('Fraction', instruction_for('math','Find the maximum of a sliding window'))
        self.assertNotIn('Fraction', instruction_for('python','Implement probability(x)'))

    def test_sequences(self):
        text = 'Return all segments with specified frequencies'
        self.assertIn('frequency maps', instruction_for('python',text,long_context=True))
        self.assertNotIn('frequency maps', instruction_for('python',text))
        for q in ('Rolling minima over a time series', 'Maximum in each sliding window'):
            prompt = instruction_for('python',q)
            self.assertIn('monotonic queue',prompt)
            self.assertIn('head < len(q)',prompt)
            self.assertIn('advancing head',prompt)
            self.assertIn('only full windows',prompt)
            archive = instruction_for('python',q,long_context=True)
            self.assertIn('monotonic queue',archive)
            self.assertIn('moving head index',archive)
            self.assertLess(len(archive),len(prompt))
        self.assertIn('hash tables', instruction_for('python','Use expected O(n) time'))
        default = instruction_for('python','Implement median(xs)')
        for q in ('Implement rolling_maximum(values)', 'Compute a moving window average',
                  'Convert maximum speeds', 'Expected output is an integer', 'Return counts of letters',
                  'Find the best subarray in O(n) expected time'):
            self.assertEqual(instruction_for('python',q),default)


if __name__=='__main__':
    unittest.main()
