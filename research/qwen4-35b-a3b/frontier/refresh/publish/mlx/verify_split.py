"""Check that a repacked GGUF changes only the three expected MTP matrices."""
import struct
import sys


def read_int(f, fmt):
    return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))[0]


def string(f):
    return f.read(read_int(f,"Q"))


def skip(f, kind, count):
    if kind==8:
        for _ in range(count):
            f.seek(read_int(f,"Q"),1)
    elif kind==9:
        for _ in range(count):
            skip(f,read_int(f,"I"),read_int(f,"Q"))
    else:
        f.seek(count*[1,1,2,2,4,4,4,1,0,0,8,8,8][kind],1)


def header(f):
    assert f.read(4)==b"GGUF" and read_int(f,"I")==3
    n,keys=read_int(f,"Q"),read_int(f,"Q")
    alignment=32
    for _ in range(keys):
        key=string(f)
        kind=read_int(f,"I")
        if key==b"general.alignment":
            assert kind==4
            alignment=read_int(f,"I")
        else:
            skip(f,kind,1)
    end=f.tell()
    f.seek(0)
    meta=f.read(end)
    tensors={}
    for _ in range(n):
        name=string(f).decode()
        dims=tuple(read_int(f,"Q") for _ in range(read_int(f,"I")))
        tensors[name]=(dims,read_int(f,"I"),read_int(f,"Q"))
    start=(f.tell()+alignment-1)//alignment*alignment
    size=f.seek(0,2)
    offsets=[start+x[2] for x in tensors.values()]+[size]
    assert len(tensors)==n and offsets==sorted(offsets)
    return meta,{name:(dims,t,offsets[i],offsets[i+1]-offsets[i])
                 for i,(name,(dims,t,_)) in enumerate(tensors.items())}


def check(a,b):
    with open(a,"rb") as f, open(b,"rb") as g:
        ma,ta=header(f)
        mb,tb=header(g)
        assert ma==mb and ta.keys()==tb.keys()
        changed=set()
        for name,(dims,t,off,size) in ta.items():
            shape,q,pos,length=tb[name]
            assert dims==shape
            if t!=q:
                assert t==12 and q in (10,11)
                changed.add(name)
                continue
            assert size==length
            f.seek(off)
            g.seek(pos)
            while size:
                n=min(size,4<<20)
                x=f.read(n)
                assert len(x)==n and x==g.read(n), name
                size-=n
        assert changed=={"blk.40.ffn_"+k+"_exps.weight" for k in ("up","gate","down")}
        print(len(ta)-len(changed),"unchanged tensors, identical metadata, changed",sorted(changed))


if __name__=="__main__":
    check(*sys.argv[1:])
