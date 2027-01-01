"""Sparse title lookups for archives. Use original text for every excerpt."""
import re
import unicodedata

WORD = re.compile(r"[^\W_]+")
# A title made of one function word rarely identifies a record.
COMMON = set("the and can who with are for what not that their has from into when its where which why how".split())


def keys(text):
    return WORD.findall(unicodedata.normalize("NFC",text).casefold())


class Titles:
    def __init__(self,text):
        self.text = text
        self.rows = []
        self.tree = {}
        # Index titles only. A long body must not disable unrelated records.
        for m in re.finditer(r"[^\r\n]+",text):
            title,sep,body = m[0].partition(": ")
            if not sep or not 1<=len(title)<=144 or not body.strip() or len(self.rows)>=4096:
                self.tree.clear()
                return
            name = keys(title.split(" (")[0])
            if name and (len(name)>1 or len(name[0])>=3 and name[0] not in COMMON):
                node = self.tree
                for word in name:
                    node = node.setdefault(word,{})
                node.setdefault(None,[]).append(len(self.rows))
            self.rows.append((m.start(),m.start()+len(title)+2,m.end()))
        if len(self.rows)<65:
            self.tree.clear()

    def mentions(self,seq):
        # Longest match wins, so a short ambiguous name cannot mask a full one.
        i = 0
        while i<len(seq):
            node = self.tree
            found = None
            j = i
            while j<len(seq) and seq[j] in node:
                node = node[seq[j]]
                j += 1
                if None in node and len(node[None])<=4:
                    found = j,node[None]
            if found:
                yield i,*found
                i = found[0]
            else:
                i += 1

    def pack(self,question,encode,budget):
        if not self.tree:
            return None
        query = keys(question)
        anchors = list(self.mentions(query))
        if not anchors or len(anchors)>4:
            return None
        covered = {i for a,b,_ in anchors for i in range(a,b)}
        clues = {word[:5] for j,word in enumerate(query) if j not in covered and len(word)>3 and word not in COMMON}
        roots = list(dict.fromkeys(i for _,_,group in anchors for i in group))
        if len(roots)>6:
            return None

        # Advance each branch once before extending any branch again. Prefer
        # references introduced by a word from the question over incidental names.
        selected = dict.fromkeys(roots)
        frontier = roots
        for depth in range(3):
            following = []
            for i in frontier:
                _,start,stop = self.rows[i]
                seq = keys(self.text[start:stop])
                candidates = {}
                for a,b,group in self.mentions(seq):
                    near = max((1/(a-k) for k in range(max(0,a-12),a) if seq[k][:5] in clues),default=0)
                    # Once both sides of a comparison have an introduction,
                    # require a fresh clue before chasing further references.
                    if depth and len(anchors)>1 and not near:
                        continue
                    for other in group:
                        if other in selected:
                            continue
                        score = 6*near + min(3,b-a)/3 + 1/(1+a/20)
                        candidates[other] = max(candidates.get(other,0),score)
                for other in sorted(candidates,key=candidates.get,reverse=True)[:2]:
                    if len(selected)>=12 or candidates[other]<0.55*max(candidates.values()):
                        break
                    selected[other] = None
                    following.append(other)
            if not following:
                break
            frontier = following
        if len(selected)==len(roots):
            return None

        def render(ranges):
            ranges = sorted(ranges)
            parts = []
            for a,b in ranges:
                if parts:
                    parts.append("\n" if self.text[a-1] in "\n\r" else " … ")
                parts.append(self.text[a:b])
            return encode("".join(parts)),ranges

        # A complete linked set costs one tokenizer call when it fits.
        spans = [(self.rows[i][0],self.rows[i][2]) for i in selected]
        packet = render(spans)
        if len(packet[0])<=budget:
            return packet
        # Keep each introduction and the first link to each selected title.
        # Extra matches cannot evict a bridge on the other side of the query.
        keep,extras = [],[]
        for i in selected:
            start,body,stop = self.rows[i]
            points = [body]+[body+m.end() for m in re.finditer(r'(?<=[.!?])(?<!\b[A-Za-z]\.)\s+(?=[A-Z0-9"])',self.text[body:stop])]+[stop]
            seen = {i}
            for a,b in zip(points,points[1:]):
                seq = keys(self.text[a:b])
                mentions = {k for _,_,group in self.mentions(seq) for k in group if k in selected}
                if a==body or mentions-seen:
                    keep.append((start if a==body else a,b))
                else:
                    hits = len(clues & {w[:5] for w in seq})
                    extras.append((-hits,a,b))
                seen.update(mentions)

        def join(n):
            merged = []
            for a,b in sorted(keep+[(x,y) for _,x,y in extras[:n]]):
                if merged and merged[-1][1]==a:
                    merged[-1] = merged[-1][0],b
                else:
                    merged.append((a,b))
            return render(merged)
        extras.sort()
        best = join(0)
        if len(best[0])>budget:
            return None
        lo,hi = 0,len(extras)
        while lo<hi:
            mid = (lo+hi+1)//2
            packet = join(mid)
            if len(packet[0])<=budget:
                lo,best = mid,packet
            else:
                hi = mid-1
        return best
