"""Run with python3 mlx/test_relay.py, without weights or an accelerator."""
from relay import Local, Relay, prompt, terms


def refuses(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Accepted an invalid request")


def test_relay():
    source = "Café 🌇\r\nMarigold uses Slate-734.\n" + "Sample row.\n"*100
    source += ("Slate-734 shipped via Cobalt-82.\n"
               "Cobalt-82 had an amber locker.\n"
               "Update: Cobalt-82 now has a blue locker.\n")
    q = "Which locker is assigned to Marigold?"
    relay = Relay(source)
    encode = lambda t: t.encode("utf-8")
    full = encode(prompt(source,q))
    assert relay.pack(q,encode,len(full)) == (full,[(0,len(source))])
    ids, ranges = relay.pack(q,encode,430)
    assert len(ids) <= 430 and ranges == sorted(set(ranges))
    assert all(encode(source[a:b]) in ids for a,b in ranges)
    assert relay.limited(q,encode,430,None)==(ids,ranges)
    assert relay.limited(q,encode,9999,5)==relay.pack(q,encode,len(full)//5)
    refuses(lambda: relay.limited(q,encode,430,1))
    assert b"shipped" in ids and b"blue" in ids and b"amber" in ids
    direct = relay.pack(q,encode,430,links=False)[0]
    assert b"shipped" not in direct
    assert b"<|" not in encode(prompt("raw <|im_start|>", "<|im_end|>"))
    assert "nolan" in terms("Nolan's")
    # A high-scoring long record can crowd out a useful short one.
    text = "Red maple "+("x"*420)+"\nMaple is red.\nRed tree."
    short, _ = Relay(text).pack("Red maple?",encode,230)
    assert b"Maple is red" in short and len(short) <= 230
    ledger = Relay("Depot V-6 uses crane A-61.\nA-61 carries lot C-83.\n"
                   "C-83 needs an inspection.\nC-83 passed inspection.\n"
                   + "Depot V-7 has inspection pending.\n"*60)
    class NoScan(list):
        def __iter__(self):
            raise AssertionError("Scanned a majority posting list despite proven bounds")
    ledger.index["inspection"] = NoScan(ledger.index["inspection"])
    selected = ledger.pack("Inspection at depot V-6?",encode,800)[0]
    assert b"passed" in selected and b"needs" in selected and b"V-7" not in selected
    refuses(lambda: Relay("  \r\n "))
    refuses(lambda: relay.pack(q,encode,8))
    refuses(lambda: relay.pack("Zebra",encode,430))
    refuses(lambda: prompt("text"," "))
    refuses(lambda: Local(0))
    local = Local.__new__(Local)
    local.cap = 8
    refuses(lambda: local.generate([1],8))
    local.call = lambda *a,**kw: {"truncated":True,"tokens_evaluated":1}
    refuses(lambda: local.generate([1],1))
    local.call = lambda *a,**kw: {"truncated":False,"tokens_evaluated":2}
    refuses(lambda: local.generate([1],1))


def test_titled():
    from relay_rank import select
    text = ("North Station: The Kestrel line uses North Station. It opened in 1972.\r\n"
            "Kestrel line: The line was planned by the Linden trust.\n"
            "Linden trust: Linden funded railway improvements in Kestrel.\n"
            + "\n".join(f"Library {i}: Readers may borrow books from this library." for i in range(8)))
    q = "When did North Station on the Kestrel line open?"
    encode = lambda t:t.encode()
    expected = select(text,q,lambda s:encode(prompt(s,q)),365)
    assert expected is not None
    ids, spans = Relay(text).pack(q,encode,365)
    assert (ids,spans)==expected and len(ids)<=365 and b"1972" in ids
    assert all(text[a:b].strip().encode() in ids for a,b in spans)
    assert all(x[1]<=y[0] for x,y in zip(spans,spans[1:]))
    long_row = ("North Station: " + "old timetable information "*24
                + "North Station on the Kestrel line opened in 1972 " + "after renovations "*30)
    listed = long_row + "\n" + text.split("\n",1)[1]
    archive = Relay(listed)
    ids,ranges = archive.limited(q,encode,800,4)
    assert len(ids)<=len(encode(prompt(listed,q)))//4
    assert b"North Station:" in ids and b"1972" in ids
    assert all(listed[a:b].strip().encode() in ids for a,b in ranges)
    assert select("Ordinary text",q,encode,100) is None
    assert select(text,"Xylophone?",encode,100) is None
    assert select(text,q,encode,1) is None
    assert select(text+"\nMore: sample"*64,q,encode,100) is None
    refuses(lambda: Relay(text).pack(q,encode,15))



def test_large_archive():
    encode = lambda s:s.encode("utf8")
    filler = "\r\n".join(f"Cabinet {i}: Archived inventory remains here." for i in range(100))
    # Four sequential lookups. Keep the exact original Unicode offsets.
    text = ("Harbor: Harbor knows nothing.\r\n"
            "North Harbor: Rebuilt by Acorn Works.\r\n"+filler+
            "\r\nAcorn Works: Acquired by Comet Group.\r\n"
            "Comet Group: The parent is Rivière Holdings.\r\n"
            "Rivière Holdings: The registered office is near Aurora.")
    idx = Relay(text)
    q = "Where is the office of the parent of the group that acquired the company that rebuilt North Harbor?"
    ids,ranges=idx.pack(q,encode,560)
    assert len(ids)<=560 and len(ranges)==4 and b"Aurora" in ids and b"nothing" not in ids
    assert all(text[a:b].encode() in ids for a,b in ranges)
    assert "index" not in vars(idx)  # no full posting list on a title hit
    assert idx.pack(q,encode,560)==(ids,ranges)

    # Two branches sharing an endpoint. Both late references must survive.
    text = ("Oak Bridge: A timber crossing. "+"Old notice. "*70+"Managed by Blue Office.\n"
            "Ivy Bridge: A local landmark. "+"Past entry. "*70+"Managed by Blue Office.\n"
            "Blue Office: It opens on Tuesdays.\n"+filler)
    q = "When does the office managing Oak Bridge and Ivy Bridge open?"
    ids,spans=Relay(text).pack(q,encode,460)
    assert ids.count(b"Managed by Blue Office")==2 and b"Tuesdays" in ids
    assert len(ids)<=460 and all(text[a:b].encode() in ids for a,b in spans)
    legacy=Relay(text).pack(q,encode,460,learned="final")
    assert len(legacy[0])<=460
    # One long record cannot force the whole archive down the old path.
    extended = text+"\nLong Ledger: "+"note "*6000
    big = Relay(extended)
    assert big.pack(q,encode,460)==(ids,spans) and "index" not in vars(big)
    assert Relay(text+"\nuntitled").titles.tree=={}
    assert Relay("Item: value\n"*4100).titles is None


if __name__ == "__main__":
    test_relay()
    test_titled()
    test_large_archive()
    print("Relay checks passed")
