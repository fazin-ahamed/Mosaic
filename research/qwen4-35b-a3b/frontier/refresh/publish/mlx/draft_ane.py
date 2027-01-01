"""Optional Core ML projection of committed DFlash prompt taps. Draft-only."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROWS=64
CHANNELS=10240
OUTPUT=2048

def convert(weight, *, export_only=False):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    if weight.shape!=(OUTPUT,CHANNELS) or weight.dtype!=np.float16 or not np.isfinite(weight).all():
        raise ValueError('Expected finite DFlash FC weights')
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,CHANNELS,1,ROWS),dtype=types.fp16)],
                opset_version=ct.target.macOS13)
    def graph(taps):
        return mb.conv(x=taps,weight=weight[:,:,None,None],name='projected')
    return ct.convert(graph,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS13,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,skip_model_load=export_only)

class Projector:
    def __init__(self,weight):
        self.model=convert(weight)
        self.worker=ThreadPoolExecutor(max_workers=1)
        self.last=None

    def _predict(self,taps):
        inp=np.ascontiguousarray(taps.T[None,:,None,:])
        out=self.model.predict({'taps':inp})['projected']
        if out.shape!=(1,OUTPUT,1,ROWS) or out.dtype!=np.float16 or not np.isfinite(out).all():
            raise ValueError('Invalid Core ML output')
        return np.ascontiguousarray(out[0,:,0,:].T)

    def check_layout(self, weight):
        # Different impulse per row exposes transposed features and row shuffles.
        # Compare against the original BF16 columns rounded to the export dtype.
        cols=np.linspace(0,CHANNELS-1,ROWS,dtype=np.int32)
        taps=np.zeros((ROWS,CHANNELS),np.float16)
        taps[np.arange(ROWS),cols]=1
        out=self._predict(taps)
        expected=weight[:,cols].T
        np.testing.assert_allclose(out,expected,rtol=0,atol=np.finfo(np.float16).tiny)
        return float(np.max(np.abs(out.astype(np.float32)-expected)))

    def submit(self,taps):
        # Never queue work behind an occupied accelerator.
        if self.last is not None and not self.last.done():return None
        if taps.shape!=(ROWS,CHANNELS):raise ValueError('Expected 64 complete draft rows')
        copy=np.array(taps,copy=True,dtype=np.float16)
        if not np.isfinite(copy).all():return None
        self.last=self.worker.submit(self._predict,copy)
        return self.last
