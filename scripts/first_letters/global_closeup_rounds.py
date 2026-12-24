"""Combine independent arrivals in the same round of a frozen join forest."""
from collections import Counter, defaultdict

from global_closeup import require


def plan(levels, arrivals):
    """Return one round per directed (anchor, donor) edge in parent-first order.

    A set bit k of a subtree means that its top component receives a donor
    during round k+1. Joining it to a parent at that time would make the
    component both a recipient and a donor. Earlier steps stay local to
    the subtree. Later arrivals are inherited by the combined component.
    A receiver can take any number of independent donors per round.
    """
    roots = set(levels)
    require(all(0 <= v <= 6 for v in levels.values()), "Invalid incoming depth")
    children = defaultdict(list)
    for i,(a,b) in enumerate(arrivals):
        require(a != b and a in levels and b in roots and not children[b],
                "Arrival must follow its own anchor and have a unique donor")
        roots.remove(b)
        children[a].append((b,i))

    choices = {}
    # At most 64 distinct six-bit histories per subtree. Retain a witness
    # for each, since a superficially earlier fit may conflict with a parent.
    for p in [b for _,b in reversed(arrivals)] + sorted(roots):
        states = {0: ()}
        for b,i in children[p]:
            added = {}
            for history in sorted(choices[b]):
                for bit in range(max(levels[p],levels[b]),6):
                    now = 1 << bit
                    if history & now:
                        continue
                    visible = (history & -now) | now
                    added.setdefault(visible, (i,b,bit+1,history))
            combined = {}
            for mask, witness in sorted(states.items()):
                for visible, step in sorted(added.items()):
                    combined.setdefault(mask | visible, witness+(step,))
            require(combined, "No valid schedule within six rounds")
            states = combined
        choices[p] = states
    result = [None]*len(arrivals)
    todo = [(root,min(choices[root])) for root in sorted(roots)]
    while todo:
        p,mask = todo.pop()
        for i,b,number,history in choices[p][mask]:
            result[i] = number
            todo.append((b,history))
    require(all(result), "Disconnected schedule")
    return result


def replay(levels, arrivals, rounds, *, internal=()):
    """Independently contract the components present at each round's start."""
    require(len(arrivals)==len(rounds) and all(1<=r<=6 for r in rounds) and
            all(0<=v<=6 for v in levels.values()), "Invalid round ledger")
    require(all(k in levels and 1 <= r <= 6 for k,r in internal)
            and len({k for k,r in internal}) == len(internal), "Invalid internal event")
    owner = {k:k for k in levels}
    depth = dict(levels)

    def root(k):
        while owner[k]!=k:
            k=owner[k]
        return k

    counts = []
    for r in range(1,7):
        pending = {}
        receivers = Counter()
        for (x,y),number in zip(arrivals,rounds):
            if number!=r:
                continue
            a,b=root(x),root(y)
            require(a!=b and b not in pending and max(depth[a],depth[b])<r,
                    "Cyclic, reused or premature donor")
            pending[b]=a
            receivers[a]+=1
        inside = set()
        for x,number in internal:
            if number != r:
                continue
            a = root(x)
            require(depth[a] < r, "Premature internal event")
            inside.add(a)
        require(inside.isdisjoint(pending), "A donor received an internal seam")
        require(receivers.keys().isdisjoint(pending), "A donor received material in the same round")
        for b,a in pending.items():
            owner[b]=a
            depth[a]=r
        for a in inside:
            depth[a] = r
        counts.append(dict(round=r,receivers=len(receivers.keys() | inside),donors=len(pending),
                           most=max(receivers.values(),default=0)))
        if internal:
            counts[-1]['internal'] = sum(t == r for _,t in internal)
    return {i:(root(i), depth[root(i)]) for i in owner}, counts
