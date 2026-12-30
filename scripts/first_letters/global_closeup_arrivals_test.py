"""global_closeup_arrivals: every rerooted completion round agrees with the independent plan."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from global_closeup_arrivals import completion_rounds, schedule_tree
from global_closeup_rounds import plan


class ScheduleTrees(unittest.TestCase):
    def test_every_rerooted_subtree_matches_the_independent_plan(self):
        generator = np.random.default_rng(9749)
        for count in range(2,13):
            for _ in range(9):
                nodes = list(range(count))
                levels = {v:int(generator.integers(0,6)) for v in nodes}
                adj = {v:[] for v in nodes}
                local = sorted(v for v in nodes if generator.random()<.25)
                for j in range(1,count):
                    i = int(generator.integers(0,j))
                    adj[i].append(j)
                    adj[j].append(i)
                fast = completion_rounds(nodes,adj,local,levels)
                incoming = {**levels,**{-v-1:levels[v] for v in local}}
                for root in nodes:
                    queue = [root]
                    edges = []
                    for i in queue:
                        for j in adj[i]:
                            if j not in queue:
                                queue.append(j)
                                edges.append((i,j))
                    edges.extend((v,-v-1) for v in local)
                    try:
                        last = max(plan(incoming,edges))
                    except ValueError:
                        last = 7
                    self.assertEqual(fast[root],last)

    def test_internal_unit_is_a_receiver(self):
        adj = {3:[6],6:[3]}
        last,root,events = schedule_tree([3,6],adj,{6},{3:5,6:5},3,6)
        self.assertEqual((last,root,events),(6,6,[(6,3,6),(6,6,6)]))
        with self.assertRaisesRegex(ValueError,'No compatible root'):
            schedule_tree([3,6],adj,{3,6},{3:5,6:5},3,6)


if __name__ == '__main__':
    unittest.main()
