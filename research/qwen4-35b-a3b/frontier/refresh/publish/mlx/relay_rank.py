"""Score titled records using question overlap and connections to other records."""
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re

WORD = re.compile(r"[^\W_]+",re.UNICODE)
COMMON = set(("a about also an and are as at be before between by can did do does for from had has have he her "
              "his how i in into is it its more of on or she that the their this to was were what when where "
              "which who whom whose with would give only short answer no explanation").split())


def words(text):
    out = []
    for token in WORD.findall(text.casefold()):
        if len(token)<2 or token in COMMON:
            continue
        if len(token)>4 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        out.append(token)
    return out


def pairs(seq):
    return set(zip(seq,seq[1:]))


def features(question, records, model="final"):
    second = model!="initial"
    seq = words(question)
    q = set(seq)
    qs = pairs(seq)
    titles = [words(t.split(" (")[0]) for t,_ in records]
    bodies = [words(s) for _,s in records]
    names = list(map(set,titles))
    docs = [set(a+b) for a,b in zip(titles,bodies)]
    phrases = [pairs(a)|pairs(b) for a,b in zip(titles,bodies)]
    df = Counter(w for d in docs for w in d)
    n = len(docs)
    idf = {w:math.log((n+1)/c)/math.log(n+1) for w,c in df.items()}
    def mass(tokens):
        return sum(idf[w] for w in sorted(tokens))
    def fraction(x,y):
        return len(x & y)/max(1,len(x))
    def includes(title,body):
        return float(bool(title) and (" "+" ".join(title)+" ") in (" "+" ".join(body)+" "))
    if second:
        # A name can distinguish the sole relevant record even when several
        # distractors repeat every individual question word.
        capital = {token for w in WORD.findall(question) if w[0].isupper() for token in words(w)}
        unique = [{w for w in d if df[w]==1} for d in docs]
        phrase_count = Counter(pair for group in phrases for pair in group)
        roots = [{w[:5] for w in d if len(w)>=5} for d in docs]
        qroots = {w[:5] for w in q if len(w)>=5}
    nodes = []
    for i,d in enumerate(docs):
        hits = d & q
        title = names[i]
        lead = set(bodies[i][:24])
        nodes.append([len(hits)/5, fraction(q,d),mass(hits)/3,
            sum(df[w]==1 for w in hits)/3, max((idf[w] for w in hits),default=0),
            len(phrases[i]&qs)/3, fraction(title,q), mass(title&q)/2,
            includes(titles[i],seq),len(title)/5,len(d)/80,mass(hits & lead)/3,
            mass(hits-title)/3,len(seq)/12,sum(w.isdigit() for w in hits)/2])
        if second:
            nodes[-1] += [len(hits & capital)/4, mass(hits & capital)/2,
                    len(unique[i] & capital)/2, sum(1/phrase_count[w] for w in sorted(phrases[i]&qs))/2,
                    len(qroots & roots[i])/4, len(qroots & (roots[i]-{w[:5] for w in hits}))/2,
                    mass(hits & lead & capital)/2, fraction(title,d & q & capital)]
        if model=="final":
            # Which part of the question is the record most likely to answer?
            start,end = set(seq[:3]),set(seq[-3:])
            nums = [w for w in d-q if w.isdigit()]
            nodes[-1] += [mass(d&start)/2,mass(d&end)/2,mass(title&start)/2,mass(title&end)/2,
                         len(lead&start)/3,len(lead&end)/3,
                         float(any(len(w)==4 for w in nums)),min(1,len(nums)/5)]
            nodes[-1] += [float(re.search(r"\b("+pat+r")\b",question,re.I) is not None)
                          for pat in ("when|year|date","who|whose","where|country","how many|how much")]
    # An edge can cover a name absent from the question or connect two
    # complementary matches. Both directions matter for a chain of references.
    edges = []
    for i,d in enumerate(docs):
        row = []
        for j,e in enumerate(docs):
            if j==i:
                continue
            bridge = (d & e)-q
            row.append([fraction(names[i],e),fraction(names[j],d),
                mass(names[i]&bridge)/2,mass(names[j]&bridge)/2,
                max((idf[w] for w in bridge),default=0),mass(bridge)/5,
                len((phrases[i]&phrases[j])-qs)/2,
                mass(q & (e-d))/3,mass(q & (d-e))/3,mass(q & d & e)/3,
                float(bool(names[i]) and names[i]==names[j])])
            if second:
                row[-1] += [sum(df[w]==2 for w in bridge)/3,
                        mass((d-e) & capital)/2,mass((e-d) & capital)/2,
                        len((roots[i]&roots[j])-qroots)/6, len(bridge & set(bodies[j][:20]))/4]
        edges.append(row)
    return nodes,edges


@lru_cache(maxsize=3)
def weights(model="final"):
    path = Path(__file__).with_name("relay_weights.json")
    if model in ("initial","second"):
        path = path.parents[1]/"evidence"/"relay95"/(model+".json")
    return json.loads(path.read_text())


def rank(question,records,model="final"):
    second = model!="initial"
    nodes,edges = features(question,records,model)
    params = weights(model)
    def layer(x,key):
        return [b+sum(a*v for a,v in zip(w,x)) for w,b in zip(params[key+".weight"],params[key+".bias"])]
    def propagate(values,key):
        result = []
        for i,row in enumerate(edges):
            others = values[:i]+values[i+1:]
            messages = (layer(edge+other,key) for edge,other in zip(row,others))
            result.append([max(0,max(group)) for group in zip(*messages)])
        return result
    pooled = propagate(nodes,"edge")
    hidden = [[max(0,v) for v in layer(node+signals,"hidden")] for node,signals in zip(nodes,pooled)]
    if second:
        context = propagate(hidden,"again")
        hidden = [[max(0,v) for v in layer(h+c,"combine")] for h,c in zip(hidden,context)]
    return [layer(h,"out") for h in hidden]


def select(text,question,encode,budget,*,model="final"):
    """Keep the title with each selected sentence. Return None for ordinary prose."""
    second = model!="initial"
    rows,starts = [],[]
    for line in re.finditer(r"[^\r\n]+",text):
        title,sep,body = line.group().partition(": ")
        if not sep or not 1<=len(title)<=144 or not body.strip() or len(rows)>=64 or len(body)>6000:
            return None
        starts.append(line.start())
        rows.append((title,body))
    if len(rows)<3:
        return None
    q = set(words(question))
    tokens = [set(words(t+" "+s)) for t,s in rows]
    if not any(q & v for v in tokens):
        return None
    predictions = rank(question,rows,model)
    scores = [s[0] for s in predictions]
    focus = model=="final"
    if focus:
        best = max(s[1] for s in predictions)
        end = [max(0,1+(s[1]-best)/3) for s in predictions]
        scores = [v+1.5*h for v,h in zip(scores,end)]
    dated = re.search(r"\b(when|year|date|decade)\b",question,re.I)
    order = sorted(range(len(rows)),key=scores.__getitem__,reverse=True)
    # Put the best sentence from each likely record ahead of extra detail.
    top = [i for j,i in enumerate(order[:8]) if j<3 or scores[i]>-2.2]
    if second:
        # Protect clues that none of the highest scoring records contains.
        covered = set().union(*(tokens[i] for i in top[:3]))
        for i in order[3:]:
            extra = (tokens[i] & q)-covered
            if extra and len(top)<8 and i not in top:
                top.append(i)
            if i in top:
                covered |= extra
    df = Counter(w for i in top for w in tokens[i])
    pieces = []
    for pos,i in enumerate(top):
        title,body = rows[i]
        start = starts[i]+len(title)+2
        names = [set(words(rows[k][0].split(" (")[0])) for k in top if k!=i]
        cuts = [0]+[m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"])",body)]+[len(body)]
        if second:
            # Long lists and infoboxes can exhaust the budget in one sentence.
            # Keep the original offsets and rejoin adjacent fragments on output.
            bounded = [0]
            for stop in cuts[1:]:
                limit = min(360,max(96,budget//2)) if focus else 360
                while stop-bounded[-1]>limit+(36 if focus else 80):
                    at = body.rfind(" ",bounded[-1]+(limit//2 if focus else 220),bounded[-1]+limit)
                    bounded.append(at+1 if at>=0 else bounded[-1]+(limit if focus else 330))
                bounded.append(stop)
            cuts = bounded
        candidates = []
        for a,b in zip(cuts,cuts[1:]):
            v = set(words(body[a:b]))
            overlap = sum(1/df[w] for w in sorted(q & v))
            bridge = sum(1 for name in names if name and name<=v)
            # A founding date can sit in the sentence after the name.
            date = 3 if dated and any(w.isdigit() and len(w)==4 for w in v-q) else 0
            value = (overlap + date + 1.5*bridge + 0.5*(a==0) + 0.15)/(1+(b-a)/500)
            if second:
                # Protect rare pieces of a name and the fact that joins two
                # records. Shared words outside the question often carry it.
                joint = sum(1 for w in v-q if df[w]==2 and len(w)>=5)
                value += 0.12*min(joint,6) + 0.7*len(pairs(words(body[a:b])) & pairs(words(question)))
            candidates.append((value,start+a,start+b))
        for j,(value,a,b) in enumerate(sorted(candidates,reverse=True)):
            priority = min(3,max(-4,scores[i]))*0.28 + math.log1p(value) - 0.25*j
            if second:
                # Prefer adjacent evidence over isolated details. Decay by
                # distance from a record's best sentence, not just by rank.
                _,left,right = max(candidates)
                gap = max(0,left-b,a-right)
                priority = 0.39*max(-4,min(4,scores[i])) + math.log1p(value) - 0.1*j
                if j and gap==0:
                    priority += 0.35
                if j==0 and 4<=pos and value>0.8:
                    priority += 0.8
            if focus:
                # Keep context around a likely answer even if the linking
                # sentence scored higher on literal question overlap.
                priority += 1.15*end[i]
                if not j and pos<5 and (value>1.0 or end[i]):
                    priority += 0.55
            if j==0 and pos<4:
                priority += 4
            pieces.append((priority,i,a,b))
    pieces.sort(reverse=True)

    def render(selected):
        parts,spans = [],[]
        for i in sorted({i for _,i,_,_ in selected}):
            ranges = [(starts[i],starts[i]+len(rows[i][0])+2)]
            for a,b in sorted((a,b) for _,k,a,b in selected if k==i):
                if ranges[-1][1]==a:
                    ranges[-1] = ranges[-1][0],b
                else:
                    ranges.append((a,b))
            parts.append(" … ".join(text[a:b].strip() for a,b in ranges))
            spans.extend(ranges)
        return encode("\n".join(parts)),spans

    lo,hi,best = 0,len(pieces),None
    while lo<hi:
        mid = (lo+hi+1)//2
        packet = render(pieces[:mid])
        if len(packet[0])<=budget:
            lo,best = mid,packet
        else:
            hi = mid-1
    keep = pieces[:lo]
    for piece in pieces[lo+1:lo+8]:
        if best and len(best[0])+5>budget:
            break
        packet = render(keep+[piece])
        if len(packet[0])<=budget:
            keep.append(piece)
            best = packet
    return best
