"""Check that pooling leaves the logical plan and all promotions intact."""
import unittest

import numpy as np

from decode import NATIVE_BYTES, native_placement


class PooledPlacement(unittest.TestCase):
    def test_equal_size_and_top_eight(self):
        rng = np.random.default_rng(2801)
        for step in range(16):
            levels = rng.integers(0,4,(40,256),dtype=np.int32)
            original = levels.copy()
            mass = rng.random(levels.shape) if step else np.zeros(levels.shape)
            f = rng.integers(0,5,levels.shape) / 8 if step else np.zeros(levels.shape)
            layout, heat = native_placement(levels,mass,f,pool=True)
            np.testing.assert_array_equal(levels,original)
            np.testing.assert_array_equal(layout>1,levels>1)
            np.testing.assert_array_equal(layout[levels>1],levels[levels>1])
            np.testing.assert_array_equal(heat,native_placement(levels,mass,f)[1])
            for lo,hi in ((0,24),(24,32),(32,40)):
                count = int((levels[lo:hi]==1).sum())
                chosen = set()
                other = []
                for i in range(lo,hi):
                    candidates = sorted(((32*f[i,e]+min(.5,np.sqrt(mass[i,e])),i,e)
                                         for e in range(256) if levels[i,e]<2), reverse=True)
                    chosen.update((i,e) for _,i,e in candidates[:8])
                    other.extend(candidates[8:])
                chosen.update((i,e) for _,i,e in sorted(other, reverse=True)[:count-len(chosen)])
                self.assertEqual(chosen,{(i+lo,e) for i,e in np.argwhere(layout[lo:hi]==1)})

    def test_invalid(self):
        levels = np.zeros((40,256),np.int32)
        with self.assertRaises(ValueError):
            native_placement(levels,levels,levels,pool=True)

    def test_block_budget(self):
        rng=np.random.default_rng(2802)
        for rows in (2,3,4):
            for ties in (False,True):
                levels=rng.integers(0,4,(40,256),dtype=np.int32)
                original=levels.copy()
                mass=rng.random(levels.shape)
                freq=rng.uniform(0,.1,levels.shape)
                if ties:
                    mass.fill(0)
                    freq.fill(0)
                layout,heat=native_placement(levels,mass,freq,pool=True,block_rows=rows)
                np.testing.assert_array_equal(original,levels)
                np.testing.assert_array_equal(layout>1,levels>1)
                np.testing.assert_array_equal(layout[levels>1],levels[levels>1])
                np.testing.assert_array_equal(heat,native_placement(levels,mass,freq)[1])
                self.assertTrue(np.all((layout==1).sum(1)>=8))
                spare=NATIVE_BYTES@((levels==1).sum(1)-(layout==1).sum(1))
                self.assertGreaterEqual(spare,0)
                self.assertLess(spare,NATIVE_BYTES.max())
                again,_=native_placement(levels,mass,freq,pool=True,block_rows=rows)
                np.testing.assert_array_equal(again,layout)

    def test_block_pool_crosses_tiers(self):
        levels=np.zeros((40,256),np.int32)
        levels[:,:64]=1
        freq=np.zeros_like(levels,dtype=float)
        freq[32:,:160]=.05
        layout,_=native_placement(levels,0*freq,freq,pool=True,block_rows=4)
        self.assertTrue(np.all(layout[32:,:160]==1))
        for pool,rows in ((False,4),(True,1),(True,5)):
            with self.assertRaises(ValueError):
                native_placement(levels,0*freq,freq,pool=pool,block_rows=rows)


if __name__ == '__main__':
    unittest.main()
