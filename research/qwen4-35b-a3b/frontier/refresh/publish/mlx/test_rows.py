from mlx_rows import gather, mx, np

def test_gather():
    mx.random.seed(17)
    w,s,b = mx.quantize(mx.random.normal((18,128)).astype(mx.bfloat16),group_size=64,bits=4)
    tables = {}
    for k,a in [('weight',w),('scales',s.view(mx.uint16)),('biases',b.view(mx.uint16))]:
        for i in range(3):
            tables[i,k] = np.asarray(a)[i*6:(i+1)*6]
    ids = np.array([[[5,5,0],[1,0,4]]])
    ref = mx.dequantize(w,s,b,group_size=64,bits=4)[mx.array(ids+np.arange(3)*6)].reshape(1,2,384)
    assert mx.array_equal(gather(tables,ids),ref).item()

if __name__ == '__main__':
    test_gather()
    print("MLX reference matches")

def test_experts():
    from experts import Routed
    from mlx_lm.layers.moe import SwitchGLU
    import mlx.nn as nn
    ref = SwitchGLU(128,64,8)
    ref.set_dtype(mx.bfloat16)
    nn.quantize(ref,bits=4,group_size=64)
    arrays = {}
    for name in ('up_proj','gate_proj','down_proj'):
        p = getattr(ref,name)
        arrays[name] = [np.asarray(p.weight),np.asarray(p.scales.view(mx.uint16)),
                        np.asarray(p.biases.view(mx.uint16))]
    routed = Routed(ref.activation,arrays)
    for n in [1,4,15,16,17,32]:
        x = mx.random.normal((1,n,128)).astype(mx.bfloat16)
        ids = mx.array([[[6,2,6,1]]*n],dtype=mx.uint32)
        a,b = routed(x,ids),ref(x,ids)
        print(n, mx.max(mx.abs(a-b)).item())
        assert mx.allclose(a,b,rtol=0.01,atol=0.001).item()

if __name__ == '__main__':
    test_experts()
