"""No checkpoint or GPU required. Run with spec/run.sh TAG tests."""
from http.client import HTTPConnection
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from serve import serve
from template import render
from placement import (MIB, SIZES, balance_host, compact_bank, file_allowance, release_file_cache, pinned_limit,
                       placement, pressure_sampler, short_cache_limit, yield_to_desktop)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "budget45"))
from test_speculative import SpeculationTests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"frontier/refresh/publish/mlx"))
from continuation import Continuation


class PressureTests(unittest.TestCase):
    def test_four_gib_verifier_reserves_scratch_and_spill(self):
        ranks=[[1/(i+1) for i in range(256)] for _ in range(40)]
        for prior in (None,ranks):
            for mib in (512,1536,2816):
                p=placement([126]*40,8192,4800*MIB,1360*MIB,6144*MIB,4096,4096,mib*MIB,prior)
                self.assertLessEqual(p["device"],1248*MIB)
                self.assertGreater(p["device"],1246*MIB)
                self.assertLessEqual(p["host"],mib*MIB)
                self.assertEqual(p["host"],p["overflow"]+sum(r*s*4096 for r,s in zip(p["ram"],SIZES)))
                for g,r,s in zip(p["slots"],p["ram"],SIZES):
                    self.assertTrue(8<=g<=g+r<=256)
                    self.assertLessEqual((256-g-r)*s*4096,p["overflow"])
        for ctx,free in ((131072,10240),(8192,4095)):
            with self.assertRaises(ValueError):
                placement([126]*40,ctx,4800*MIB,1360*MIB,6144*MIB,free,4096)
        for bad in (ranks[:-1],[[float("nan")]*256]*40):
            with self.assertRaises(ValueError):
                placement([126]*40,8192,4800*MIB,1360*MIB,6144*MIB,4096,4096,prior=bad)

    def test_pressure_sheds_only_recent_swap_and_detects_stalls(self):
        counts=iter([0,16*MIB,21*MIB,21*MIB,21*MIB])
        ticks=iter([0.,20.,21.,22.,23.])
        stalls=iter([0.,0.,.26,.0])
        rooms=iter([15,15,15,15,10])
        released=[]
        check=pressure_sampler(lambda:next(counts),lambda:next(stalls),lambda:next(rooms)<<30,
                               released.append,lambda:next(ticks))
        check()
        self.assertFalse(released)
        check(); check(); check()
        self.assertEqual(released,["swap_out","memory_stall","low_available"])
        self.assertEqual(short_cache_limit(3072*MIB,low_swap=True),1024*MIB)

    def test_compaction_preserves_resident_and_concurrent_layers(self):
        gpu=[136,100,90,76]*10
        ram=[120,32,25,0]*10
        host,spill=compact_bank(dict(slots=gpu,ram=ram))
        keep=[120,32,8,0]*10
        self.assertEqual(spill,180*262*4096)
        self.assertEqual(host-spill,sum(s*n*4096 for s,n in zip(SIZES,keep)))
        with self.assertRaises(ValueError):
            compact_bank(dict(slots=gpu,ram=ram[:-1]))

    def test_spare_ram_replaces_gpu_slots_without_losing_residency(self):
        ranks=[[1/(i+1) for i in range(256)] for _ in range(40)]
        for ctx in (8192,131072):
            for cap in (6144,8192):
                for mib in (512 if ctx==8192 else 768,1408,2304,3600,6400):
                    args=([126]*40,ctx,8192*MIB,1360*MIB,9000*MIB,11000,cap,mib*MIB)
                    p=placement(*args,prior=ranks)
                    moved=p["moved_to_host"]
                    self.assertEqual(placement(*args)["device"]-p["device"],moved)
                    self.assertEqual(moved>0,mib>1408)
                    self.assertLessEqual(moved,512*MIB)
                    self.assertLessEqual(p["host"],min(mib,3200 if cap==6144 else mib)*MIB)
                    self.assertEqual(p["host"],p["overflow"]+sum(r*s*4096 for r,s in zip(p["ram"],SIZES)))
                    for g,r,s in zip(p["slots"],p["ram"],SIZES):
                        self.assertTrue(8<=g<=g+r<=256)
                        self.assertLessEqual((256-g-r)*s*4096,p["overflow"])

    def test_tight_short_session_keeps_all_experts_addressable(self):
        self.assertEqual(short_cache_limit(865*MIB),512*MIB)
        self.assertEqual(short_cache_limit(2200*MIB),664*MIB)
        self.assertEqual(short_cache_limit(4096*MIB,768*MIB),768*MIB)
        for cap in (6144,8192):
            args=([126]*40,8192,3200*MIB,1360*MIB,865*MIB,10240,cap)
            tight=placement(*args,cache_limit=short_cache_limit(865*MIB))
            self.assertEqual(tight["slots"],placement(*args)["slots"])
            self.assertLessEqual(tight["host"],512*MIB)
            self.assertEqual(tight["host"],tight["overflow"]+sum(
                r*s*4096 for r,s in zip(tight["ram"],SIZES)))
            for g,r,s in zip(tight["slots"],tight["ram"],SIZES):
                self.assertGreater(r,0)
                self.assertLessEqual((256-g-r)*s*4096,tight["overflow"])
            with self.assertRaises(ValueError):
                placement(*args,cache_limit=511*MIB)

    def test_swapout_without_stalls(self):
        counts=iter([5000*MIB,5000*MIB,5010*MIB,5020*MIB,5021*MIB])
        sample=pressure_sampler(lambda:next(counts),lambda:.02,lambda:14<<30)
        self.assertEqual(sample(),.02)
        self.assertEqual(yield_to_desktop(sample,lambda _:None),1.)

    def test_headroom_drops_before_swapout(self):
        rooms=iter([15,13,11,9,11,11])
        sample=pressure_sampler(lambda:0,lambda:0.,lambda:next(rooms)<<30)
        self.assertEqual(sample(),0.)
        self.assertEqual(yield_to_desktop(sample,lambda _:None),1.)
        self.assertEqual(sample(),0.)

    def test_pacing_only_under_pressure_and_bounded(self):
        waits=[]
        self.assertEqual(yield_to_desktop(lambda: .05, waits.append),0.)
        self.assertEqual(waits,[])
        readings=iter([.41,.35,.2])
        self.assertEqual(yield_to_desktop(lambda: next(readings),waits.append),1.)
        self.assertEqual(waits,[.5,.5])
        self.assertEqual(yield_to_desktop(lambda: 1.5,waits.append),4.)
        self.assertEqual(sum(waits),5.)


class ContinuationTests(unittest.TestCase):
    def test_prompt_and_committed_prefix_only(self):
        index=Continuation([1,2,3,4,5,77777,8,9,1,2,3,4])
        self.assertEqual(index.lookup(2,[5],5),[77777,8])
        self.assertEqual(index.lookup(2,[6],5),[])
        self.assertEqual(index.lookup(2,minimum=5),[])
        index.observe([5])
        self.assertEqual(index.lookup(2,minimum=5),[77777,8])
        index.observe([7,8,9,1,2,3,4,5])
        self.assertEqual(index.lookup(2,minimum=5),[7,8])

    def test_ties_boundaries_and_rollover(self):
        prefix=list(range(8))
        index=Continuation(prefix+[123]+prefix+[456]+prefix)
        self.assertEqual(index.lookup(1),[])
        self.assertEqual(index.lookup(0),[])
        index.observe(list(range(5000)))
        self.assertLessEqual(len(index.ids),4096)
        self.assertEqual(index.lookup(1),[])

    def test_rejected_prompt_span_never_streams(self):
        import numpy as np
        from types import SimpleNamespace
        from test_speculative import Target, Draft
        from speculative import speculate
        # The real target counts from one. The prompt offers a false third token.
        prefix=list(range(20,27))
        prompt=prefix+[1,2,999,999]+prefix
        spans=Continuation(prompt)
        target=Target(6,-1)
        streamed=[]
        args=SimpleNamespace(draft=Draft(-1),block_verify=True,speculate=3,
                             continuation=spans,hash_logits=False,answer_mode=False,emit=streamed.extend)
        ids=[1]
        _,info=speculate(target,args,ids,*[np.empty((8,1)) for _ in range(4)],np.empty(8),[],None,None)
        self.assertEqual(info["span_accepted"],1)
        self.assertEqual(info["span_proposed"],3)
        self.assertEqual(streamed,[2,3,4,5,6])
        self.assertEqual(spans.ids,prompt+ids)
        self.assertEqual(target.committed,args.draft.history)

    def test_neural_prefix_selects_tail_without_learning_rejected_ids(self):
        import numpy as np
        from types import SimpleNamespace
        from test_speculative import Target, Draft
        from speculative import speculate
        prompt=[20,21,22,1,2,3,90001,20,21,22]
        spans=Continuation(prompt)
        target=Target(5,-1)
        draft=Draft(2)
        draft.margins=[1.,0.,0.]
        args=SimpleNamespace(draft=draft,block_verify=True,speculate=3,draft_margin=.15,
                             continuation=spans,hash_logits=False,answer_mode=False)
        ids=[1]
        _,info=speculate(target,args,ids,*[np.empty((8,1)) for _ in range(4)],np.empty(8),[],None,None)
        self.assertEqual((info["span_accepted"],info["span_proposed"]),(1,2))
        self.assertEqual(ids,[1,2,3,4,5])
        self.assertEqual(spans.ids,prompt+ids)


class PipelineTests(unittest.TestCase):
    def test_small_and_resident_layers_stay_serial(self):
        from verify_long import check_pipeline
        plan=dict(slots=[128,128,224,223],ram=[31,32,32,32],direct_index=True)
        logged="Mosaic ZUP direct Q8 index\nparallel layer mask: 000000000a"
        self.assertEqual(check_pipeline(plan,logged),2)
        with self.assertRaises(ValueError):
            check_pipeline(plan,logged[:-1]+"f")
        with self.assertRaises(ValueError):
            check_pipeline(plan,logged.splitlines()[-1])


class PredictionTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux AIO")
    def test_packet_reads_and_eviction(self):
        with tempfile.TemporaryDirectory() as folder:
            binary=Path(folder)/"demand"
            source=Path(__file__).with_name("test_demand.cpp")
            subprocess.run(["g++","-std=c++17","-O2",source,"-o",binary],check=True)
            subprocess.run([binary],cwd=folder,check=True)

    def test_demand_only_publication_and_credit(self):
        with tempfile.TemporaryDirectory() as folder:
            binary=Path(folder)/"predict"
            source=Path(__file__).with_name("test_predict.cpp")
            subprocess.run(["g++","-std=c++17","-O2",source,"-o",binary],check=True)
            subprocess.run([binary],check=True)


class PlacementTests(unittest.TestCase):
    def test_balance_preserves_spill_guard_and_device(self):
        prior=[[1/(1+i+l) for i in range(256)] for l in range(40)]
        for limit in (768,1024,2200,3500,6400):
            plan=placement([126]*40,131072,8192*MIB,1360*MIB,cache_limit=limit*MIB)
            result=balance_host(plan,prior)
            self.assertLessEqual(result["host"],plan["host"])
            self.assertEqual(result["slots"],plan["slots"])
            self.assertEqual(result["host"],sum(x*y*4096 for x,y in zip(SIZES,result["ram"]))+result["overflow"])
            for s,g,r,old in zip(SIZES,result["slots"],result["ram"],plan["ram"]):
                self.assertTrue(min(32,old)<=r<=256-g)
                self.assertLessEqual((256-g-r)*s*4096,result["overflow"])
        with self.assertRaises(ValueError):
            balance_host(plan,[[float('nan')]*256]*40)

    def test_file_cache_release_is_bounded_and_never_swaps(self):
        with tempfile.TemporaryDirectory() as folder:
            group=Path(folder)
            sizes=iter([1000*MIB,1500*MIB,2000*MIB])
            self.assertEqual(release_file_cache(1900*MIB,lambda: next(sizes),group),1000*MIB)
            self.assertEqual((group/"memory.reclaim").read_text(),f"{400*MIB} swappiness=0")
            # No progress, or a kernel without the option, must end quietly.
            self.assertEqual(release_file_cache(1900*MIB,lambda: 1000*MIB,group),0)
            self.assertEqual(release_file_cache(1900*MIB,lambda: 1000*MIB,group/"missing"),0)
            (group/"memory.reclaim").unlink()
            self.assertEqual(release_file_cache(900*MIB,lambda: 1000*MIB,group),0)
            self.assertFalse((group/"memory.reclaim").exists())

    def test_pin_limit_uses_free_pages_before_reclaim(self):
        # Desktop pressure stop and successful automatic run respectively.
        self.assertLess(pinned_limit(6062538752,1360*MIB),4086669312)
        self.assertGreaterEqual(pinned_limit(7154483200,1360*MIB),3921625088)
        self.assertEqual(pinned_limit(7154483200,1360*MIB,2304*MIB),2304*MIB)
        self.assertEqual(pinned_limit(0,1360*MIB),768*MIB)

    def test_benchmark_cap_cannot_expand_memory(self):
        policy=Path(__file__).resolve().parents[3]/"artifacts/goal_loop/run-20261231-ora/placementBuild3/policy.json"
        base=json.loads(policy.read_bytes())["chosen"]["slots"]
        for cap in (6144,8192):
            args=(base,131072,8192*MIB,1360*MIB,9000*MIB,10240,cap)
            smallest=placement(*args,cache_limit=768*MIB)
            self.assertLessEqual(smallest["host"],768*MIB)
            self.assertEqual(smallest["slots"],placement(*args)["slots"])
            self.assertEqual(placement(*args),placement(*args,cache_limit=13000*MIB))
            with self.assertRaises(ValueError):
                placement(*args,cache_limit=767*MIB)
            self.assertEqual(placement(*args[:4],0,*args[5:],cache_limit=4096*MIB),smallest)

    def test_file_allowance_excludes_pressure_and_dirty_pages(self):
        mem={"MemFree":1800*MIB,"Inactive(file)":9000*MIB,"Mapped":1600*MIB,
             "Dirty":300*MIB,"Writeback":100*MIB}
        self.assertEqual(file_allowance(mem,8192,0),1400*MIB)
        self.assertEqual(file_allowance(mem,6144,0),1400*MIB)
        self.assertEqual(file_allowance(mem,8192,.11),0)
        self.assertEqual(file_allowance(dict(mem,MemFree=900*MIB),8192,0),0)
        mem["Inactive(file)"]=10*MIB
        self.assertEqual(file_allowance(mem,8192,0),0)
        mem["Inactive(file)"]=14000*MIB
        self.assertEqual(file_allowance(mem,8192,0),2048*MIB)

    def test_ephemeral_space_is_reserved_before_admission(self):
        policy=Path(__file__).resolve().parents[3]/"artifacts/goal_loop/run-20261231-ora/placementBuild3/policy.json"
        base=json.loads(policy.read_bytes())["chosen"]["slots"]
        overhead=1360*MIB
        for ctx in (8192,131072):
            previous=0
            for mib in (768,1024,1300,2048,2600,3120,3200,4096,8192):
                plan=placement(base,ctx,mib*MIB+overhead+1,overhead)
                fixed = sum(u*r*4096 for u,r in zip(SIZES,plan["ram"]))
                self.assertEqual(plan["host"],fixed+plan["overflow"])
                self.assertLessEqual(plan["host"],max(768,mib-512)*MIB)
                self.assertGreaterEqual(plan["host"],previous)
                previous=plan["host"]
                for u,g,r in zip(SIZES,plan["slots"],plan["ram"]):
                    self.assertTrue(8<=g<256 and 0<=r<=256-g)
                    self.assertLessEqual((256-g-r)*u*4096, plan["overflow"])
            with self.assertRaises(ValueError):
                placement(base,ctx,overhead+768*MIB,overhead)
            self.assertEqual(plan["overflow"],0)
            self.assertTrue(all(g+r==256 for g,r in zip(plan["slots"],plan["ram"])))
            self.assertEqual(plan["device"]+plan["host"],sum(SIZES)*MIB)
            for free,limit in [(900,768),(3136,1536),(6144,4608)]:
                sized=placement(base,ctx,8192*MIB,overhead,free*MIB)
                self.assertEqual(sized,placement(base,ctx,overhead+(limit+512)*MIB+1,overhead))
            for gpu in (9728,9900,10240,11000):
                sized=placement(base,ctx,overhead+768*MIB+1,overhead,0,gpu)
                self.assertGreaterEqual(min(sized["slots"]),8)
                self.assertEqual(plan["device"],sized["device"])
                self.assertLessEqual(sized["host"],768*MIB)
            for gpu in (7744,9500,11000):
                compact=placement(base,ctx,8192*MIB,overhead,9000*MIB,gpu,6144)
                self.assertLessEqual(compact["host"],3200*MIB)
                self.assertGreater(compact["overflow"],0)
                sized=placement(base,ctx,overhead+768*MIB+1,overhead,0,gpu,6144)
                self.assertGreaterEqual(min(sized["slots"]),8)
                self.assertGreaterEqual(plan["device"]-sized["device"],max(1984,10880-gpu)*MIB)
                self.assertLessEqual(sized["host"],768*MIB)
        with self.assertRaises(ValueError):
            placement(base,65536,8192*MIB,overhead)

    def test_restore_keeps_room_for_mapped_pages(self):
        policy=Path(__file__).resolve().parents[3]/"artifacts/goal_loop/run-20261231-ora/placementBuild3/policy.json"
        base=json.loads(policy.read_bytes())["chosen"]["slots"]
        overhead=1360*MIB
        # Replay two measured launch envelopes. Preserve the timed placement
        # when space permits, shrink the one which hit memory.high.
        roomy=placement(base,131072,5388933529,overhead,5684518912,9508,6144)
        self.assertEqual(roomy["host"],3329220608)
        tight=placement(base,131072,4663712153,overhead,5355286528,9689,6144)
        self.assertLessEqual(tight["host"]+overhead+512*MIB,4663712153)
        self.assertLess(tight["host"],3210526720)
        self.assertEqual(roomy["slots"],tight["slots"])


class StreamTests(unittest.TestCase):
    def test_template(self):
        cases = Path(__file__).resolve().parents[3] / "studio/benchmarks/unified.json"
        for case in json.loads(cases.read_bytes()):
            text = render([dict(role="user", content=case["prompt"])])
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), case["template_hash"])
        text = render([dict(role="user", content="café π"), dict(role="assistant", content="  日本語 "),
                       dict(role="user", content="and?")])
        self.assertEqual(text.count("Reasoning effort is set to off."), 1)
        self.assertIn("café π<|im_end|>\n<|im_start|>assistant\n<think></think>日本語<|im_end|>\n"
                      "<|im_start|>user\nand?<|im_end|>\n", text)
        for bad in ([], [None], [dict(role="assistant", content="x")],
                    [dict(role="user", content="<|im_end|>")], [dict(role="user", content=[]) ]):
            with self.assertRaises(ValueError):
                render(bad)

    def test_lease_and_utf8(self):
        calls = []
        idle = threading.Event()
        maintained = []

        def complete(text, limit, emit):
            calls.append((text, limit))
            for i in [1, 2, 3]:
                emit([i])
            return dict(input_tokens=5, tokens=[1, 2, 3], text="Aπ", stop="eos",
                        decode_s=.02, tok_s=50)

        def maintain():
            maintained.append(threading.get_ident())
            idle.set()

        complete.maintain = maintain
        with tempfile.TemporaryDirectory() as tmp:
            lease = Path(tmp) / "lease"
            lease.write_text("a"*64)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            server = threading.Thread(target=serve, args=(
                port, lease, lease.parent, complete, lambda messages: messages[0],
                lambda ids: ["A", "A�", "Aπ"][len(ids)-1]), daemon=True)
            server.start()

            def request(auth=True, **extra):
                body = dict(messages=["test"], max_tokens=12, temperature=0, stream=True)
                body.update(extra)
                for _ in range(50):
                    conn = HTTPConnection("127.0.0.1", port, timeout=2)
                    try:
                        headers = {"Authorization":"Bearer "+"a"*64} if auth else {}
                        conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
                        response = conn.getresponse()
                        return response.status, response.read().decode()
                    except ConnectionRefusedError:
                        time.sleep(.01)
                    finally:
                        conn.close()
                self.fail("worker failed to start")

            try:
                self.assertEqual(request(False)[0], 401)
                for extra in (dict(temperature=.1), dict(tools=[]), dict(response_format={}),
                              dict(max_tokens=4097), dict(max_tokens=True)):
                    self.assertEqual(request(**extra)[0], 400)
                status, data = request()
                self.assertEqual(status, 200)
                frames = [line[6:] for line in data.splitlines() if line.startswith("data: ")]
                self.assertEqual(frames.pop(), "[DONE]")
                items = list(map(json.loads, frames))
                self.assertEqual("".join(it["choices"][0]["delta"]["content"] for it in items), "Aπ")
                self.assertEqual(items[-1]["usage"]["total_tokens"], 8)
                self.assertEqual(items[-1]["choices"][0]["finish_reason"], "stop")
                self.assertEqual(calls, [("test", 12)])
                self.assertTrue(idle.wait(timeout=3))
                self.assertEqual(set(maintained), {server.ident})
                self.assertEqual(request(max_tokens=4096)[0], 200)
                self.assertEqual(calls[-1], ("test", 4096))
            finally:
                lease.unlink()
                server.join(timeout=2)
            self.assertFalse(server.is_alive())


if __name__ == "__main__":
    unittest.main()
