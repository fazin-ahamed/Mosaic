"""Greedy commit protocol without model files or CUDA."""
import ctypes as ct
from types import SimpleNamespace
import unittest

import numpy as np

from speculative import speculate, repeated_draft, VerificationWindow


class Target:
    """A token t always predicts t+1. Check every committed input."""
    def __init__(self,eos,refresh):
        self.eos=eos
        self.refresh=refresh
        self.committed=[]
        self.discarded=[]
        self.trials=[]

    def live_eog(self,t):
        return t==self.eos

    def live_position(self):
        return 42+len(self.committed)

    def live_trial(self,inputs,n,outputs):
        self.trials.append((self.live_position()+1,n))
        self.block=list((ct.c_int*n).from_address(inputs.value))
        (ct.c_int*n).from_address(outputs.value)[:]=[i+1 for i in self.block]
        self.index=0
        return 0

    def live_step(self,t,*buffers):
        self.block=[t]
        self.committed.append(t)
        return t+1

    def live_keep(self,*buffers):
        self.committed.append(self.block[self.index])
        self.index+=1
        return int(len(self.committed)==self.refresh)

    def live_end_trial(self):
        self.discarded.extend(self.block[self.index:])
        return self.index if self.index<len(self.block) else 0


class Draft:
    def __init__(self,miss):
        self.rows=1
        self.vocab=65536
        self.miss=miss
        self.tmp=[None]*8
        self.history=[]

    def propose(self,t,k):
        return [t+i if i!=self.miss else 999 for i in range(1,k+1)]

    def capture(self,target,n,offset=0):
        self.tmp[offset:offset+n]=target.block

    def ingest(self,n):
        self.history.extend(self.tmp[:n])
        self.rows+=n

    def sync(self):
        self.synced=True


class SpeculationTests(unittest.TestCase):
    def test_repeat_uses_committed_history_only(self):
        self.assertEqual(repeated_draft([1,2,3,4,5,1,2],3,2),[3,4,5])
        self.assertEqual(repeated_draft([1,2,3,4,5,1,2],3,3),[])
        self.assertEqual(repeated_draft([1,2,1,2],3,2),[])
        self.assertEqual(repeated_draft([1,2,3,4,5,1,2],3,0),[])

    def test_storage_aware_width(self):
        w=VerificationWindow()
        for i in range(6): w.observe(4,1,0)
        self.assertEqual(w.width(3),3)
        for i in range(5): w.observe(4,1,20<<20)
        self.assertEqual(w.width(3),1)
        for i in range(6): w.observe(4,4,0)
        self.assertEqual(w.width(3),3)
        trials=self.check(True,3,1,129,adaptive=True)
        self.assertIn(2,[n for _,n in trials])
        self.assertIn(4,[n for _,n in trials[8:]])

    def check(self,block,width,miss,cap,eos=-1,refresh=-1,fence=-1,margins=None,adaptive=False):
        target=Target(eos,refresh)
        target.live_fetched=lambda: len(target.trials)*(24<<20)
        draft=Draft(miss)
        streamed=[]
        def emit(committed):
            streamed.extend(committed)
            self.assertEqual(target.committed, draft.history)
            self.assertEqual(len(streamed),len(target.committed))
        args=SimpleNamespace(draft=draft,block_verify=block,speculate=width,adaptive_width=adaptive,
                             hash_logits=True,answer_mode=fence>0,draft_vocab=65536,emit=emit)
        if margins is not None:
            draft.margins=margins
            args.draft_margin=0.5
        tokens=[1]
        digests=[]
        def decode(_,ids):
            return 'x\n```' if fence in ids else 'x'
        buffers=[np.empty((cap-1,1)) for _ in range(4)]
        stop,s=speculate(target,args,tokens,*buffers,np.empty(cap-1),digests,
                         decode,lambda lib:lib.committed[-1])
        last=min(i for i in (eos,cap,fence) if i>0)
        self.assertEqual(tokens,list(range(1,last+1)))
        self.assertEqual(streamed,tokens[1:])
        self.assertEqual(draft.history,tokens[:-1])
        self.assertEqual(target.committed,draft.history)
        self.assertEqual(digests,draft.history)
        self.assertEqual(stop,2 if fence==last else None)
        self.assertTrue(draft.synced)
        self.assertEqual(len(target.discarded),s['rollback_rows'])
        self.assertEqual(s['target_rows'],last-1+s['rollback_rows']+s['replayed'])
        self.assertEqual(s['accepted']+s['bonus']+s['corrections'],last-1)
        self.assertEqual(s['accepted'],sum(i*n for i,n in enumerate(s['accepted_histogram'])))
        self.assertEqual(s['cycles'],sum(s['accepted_histogram']))
        if block: self.assertEqual(s['proposed']+s['cycles'],sum(n for _,n in target.trials))
        if miss==1: self.assertEqual(s['accepted'],0)
        return target.trials

    def test_prune_before_verification(self):
        for margins,width in [([0.1,1,1],2),([1,0.1,1],2),([1,1,0.1],3),([1,1,0.5],4)]:
            for miss in range(1,5):
                trials=self.check(True,3,miss,31,margins=margins)
                self.assertEqual(trials[0][1],width)
                self.assertTrue(all(n<=width for _,n in trials))

    def test_block_stops_before_unusable_end_rows(self):
        for eos in range(2,9):
            trials=self.check(True,7,8,15,eos=eos)
            self.assertEqual([n for _,n in trials],[eos-1])
        # A wrong draft end must still emit the target's correction.
        trials=self.check(True,3,1,9,eos=999)
        self.assertEqual([n for _,n in trials],[1]*8)

    def test_no_trial_straddles_pool_or_cache_growth(self):
        for k in (1,3,7):
            for miss in (1,2,k+1):
                trials=self.check(True,k,miss,485)
                for first,n in trials:
                    last=first+n-1
                    self.assertEqual((first+1)//256,(last+1)//256)
                    self.assertEqual(first//256,last//256)
                self.assertIn((255,1),trials)
                self.assertIn((511,1),trials)

    def test_all_prefix_lengths_and_partial_last_blocks(self):
        for block in [False,True]:
            for k in range(1,8):
                for miss in range(1,k+2):
                    for cap in range(2,2*k+5):
                        self.check(block,k,miss,cap)

    def test_eos_fence_and_early_refresh(self):
        for block in [False,True]:
            for at in range(1,10):
                self.check(block,7,8,15,eos=at)
                self.check(block,7,8,15,fence=at+1)
                self.check(block,7,8,15,refresh=at)


if __name__=='__main__':
    unittest.main()
