"""Per-request, bounded suffix matches for draft suggestions. No model dependencies."""
from collections import deque


class Continuation:
    def __init__(self, prompt):
        self.ids = []
        self.ends = {}
        self.observe(prompt[-2048:])

    def observe(self, committed):
        # Index a suffix only once its following ID is known. A rejected
        # draft, including one used in a lookup, never becomes history.
        for token in committed:
            if len(self.ids) >= 4:
                key = tuple(self.ids[-4:])
                self.ends.setdefault(key, deque(maxlen=8)).append(len(self.ids))
            self.ids.append(int(token))
        if len(self.ids) > 4096:
            self.__init__(self.ids[-2048:])

    def lookup(self, count, prefix=(), minimum=8):
        """Extend a proposed prefix only if the best matching spans agree."""
        if count <= 0 or len(self.ids) + len(prefix) < minimum:
            return []
        query = (self.ids[-32:] + list(prefix))[-32:]
        candidates = self.ends.get(tuple(query[-4:]))
        if not candidates:
            return []
        best = minimum - 1
        result = []
        for end in reversed(candidates):
            if end + count > len(self.ids):
                continue
            matched = 4
            while (matched < min(end, len(query)) and
                   self.ids[end - matched - 1] == query[-matched - 1]):
                matched += 1
            if matched > best:
                best = matched
                result = self.ids[end:end+count]
            elif matched == best and self.ids[end:end+count] != result:
                result = []
        return result
