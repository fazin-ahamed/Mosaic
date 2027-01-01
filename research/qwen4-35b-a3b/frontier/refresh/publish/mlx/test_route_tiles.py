"""No model download. --metal additionally checks actual dispatched BF16 bits."""
import random
import sys
from route_tiles import tiles, project


def check_plan():
    rng = random.Random(124)
    for capacity in (8, 16, 32, 48):
        for n in (8, 16, 24, 32):
            for slots in [[0]*n, list(range(n))[:capacity],
                          *[[rng.randrange(capacity) for _ in range(n)] for _ in range(128)]]:
                seen = set()
                for slot, count, *rows in tiles(slots, capacity):
                    assert 1 <= count <= 4 and len(rows) == 4
                    for row in rows[:count]:
                        assert slots[row] == slot and row not in seen
                        seen.add(row)
                assert seen == set(range(len(slots)))
    for slot in (-1, 8):
        try:
            tiles([slot], 8)
        except ValueError:
            continue
        raise AssertionError('Invalid slot accepted')


def check_metal():
    import mlx.core as mx
    if not mx.metal.is_available():
        raise RuntimeError("Apple Metal device required")
    mx.set_default_device(mx.gpu)
    mx.random.seed(142)
    for k,n,fanout in [(2048,1024,8), (512,2048,1)]:
        weights = mx.quantize(mx.random.normal((8,n,k)).astype(mx.bfloat16),group_size=64,bits=4)
        for length in (2,3,4):
            shape = (1,length,8)
            for slots in [[(i+i//8)%8 for i in range(length*8)], [0]*length*8,
                          [i%5 for i in range(length*8)]]:
                x = mx.random.normal((1,length,8//fanout,1,k)).astype(mx.bfloat16)
                ids = mx.array(slots, dtype=mx.uint32).reshape(shape)
                plan = mx.array(tiles(slots,8), dtype=mx.uint32)
                want = mx.gather_qmm(x,*weights,rhs_indices=ids,transpose=True,group_size=64,bits=4)
                got = project(x,plan,shape,weights,fanout)
                if got.shape!=want.shape or not mx.array_equal(want.view(mx.uint16),got.view(mx.uint16)).item():
                    raise RuntimeError(f"Metal projection mismatch at K={k}, width={length}. Discard this kernel.")


if __name__ == '__main__':
    check_plan()
    if '--metal' in sys.argv:
        check_metal()
    print('Route tile tests passed. Metal executed:', '--metal' in sys.argv)
