"""Run with python -B scripts/first_letters/global_closeup_rejoin_test.py."""
import unittest

import numpy as np

import global_closeup_rejoin as repair
from global_closeup_selective_test import strip


class Rejoin(unittest.TestCase):
    def test_originally_large_and_disjoint(self):
        ch,faces,uv,h = strip(6)
        ch[uv[:,0]>4] = 2
        moved = np.array([False,True,False])
        before = ch,faces,uv,h
        live = ~moved[ch[faces]].any(1)
        after = ch,faces[live],uv,h
        # One square only contacts the missing strip at one boundary edge.
        self.assertEqual(repair.stranded(before,after,moved,3),[])
        # Two strips share the boundary and now have two actual edges.
        xy = np.vstack((uv,uv[-7:]+[0,1]))
        labels = np.r_[ch,ch[-7:]]
        f = np.vstack((faces,faces+7))
        prev = labels,f,xy,h
        new = labels,f[~moved[labels[f]].any(1)],xy,h
        self.assertEqual(repair.stranded(prev,new,moved,5),
                         [dict(charts=[2],pixels=2,edges=2)])
        self.assertEqual(repair.stranded(prev,new,moved,13),[])
        self.assertEqual(repair.stranded(prev,new,np.zeros(3,bool),5),[])
        labels[labels==2] = 0
        self.assertEqual(repair.stranded(prev,new,moved,5),[])

    def test_contacts_agree_independently(self):
        x = np.array([1+0j,30+6j,-2+48j])
        span = np.full(3,18.)
        target = 1j*x+(14-7j)
        r,t,gaps,_ = repair.rigid_group(x,target,1j*np.ones(3),span)
        self.assertAlmostEqual(abs(r-1j),0.)
        self.assertAlmostEqual(abs(t-(14-7j)),0.)
        self.assertLess(gaps.max(),1.e-9)
        target[2] += 30j
        self.assertIsNone(repair.rigid_group(x,target,1j*np.ones(3),span))

    def test_independent_anchor_charts(self):
        links = np.zeros(2,dtype=repair.LINKS)
        links['a'] = [9,1]
        links['b'] = [1,9]
        links['span'] = 20
        anchors = {1:dict(rotation=1+0j,center=0j)}
        local = {9:(1+0j,0j)}
        self.assertIsNone(repair.placement(dict(charts=[9]),links,anchors,local))
        links['a'][1] = 2
        anchors[2] = anchors[1]
        evidence,poses = repair.placement(dict(charts=[9]),links,anchors,local)
        self.assertEqual(evidence['anchors'],[1,2])
        self.assertEqual(poses,[(9,1+0j,0j)])

    def test_only_measured_anchors(self):
        h = np.zeros(1,repair.PATCH)[0]
        h['w'],h['h'],h['step'] = 30,10,4
        v = np.zeros(10,repair.POINT)
        v['uv'][:,0] = np.arange(10)
        v['normal'][:,1] = 1
        v['chart'] = [1]*4+[7]*2+[2]*4
        base = v[v['chart']!=7].copy()
        base['component'] = 91
        local = (h,v,None)
        added,reason = repair.align((h,base),local,[7])
        self.assertEqual(reason,'matched')
        self.assertEqual(added['component'].tolist(),[91,91])
        base['component'][4:] += (1<<28)
        self.assertIsNone(repair.align((h,base),local,[7])[0])
        base['component'][4:] = 94
        votes = []
        repair.align((h,base),local,[7],bridge=votes)
        self.assertEqual(votes,[91,94])
        original = (h.tobytes(),base.tobytes(),b'',b'')
        grouped = repair.relabeled(original,[dict(components=votes)])
        self.assertTrue((np.frombuffer(grouped[1],repair.POINT)['component']==91).all())
        base['uv'][4,0] = 4
        base['xyz'][4,0] = 4.
        self.assertEqual(repair.align((h,base),local,[7])[1],'occupied_cell')
        with self.assertRaisesRegex(ValueError,'existing charts'):
            repair.relabeled((b'',base.tobytes(),b'',b''),[dict(components=votes)])

    def test_loss_cannot_hide_behind_receiver(self):
        before = {1:(100,40,2),2:(500,0,1),3:(90,2,2)}
        after = {1:(60,0,1),2:(542,0,1),3:(90,2,2)}
        stats = repair.outcome(before,after,[1],2)
        self.assertTrue(stats['passes'])
        self.assertEqual((stats['useful'],stats['coverage']),(42,2))
        after[1] = 60,0,4
        self.assertFalse(repair.outcome(before,after,[1],2)['passes'])
        after[1] = 59,0,1
        self.assertFalse(repair.outcome(before,after,[1],2)['passes'])
        after[1] = 60,0,1
        after[3] = 90,3,3
        self.assertEqual(repair.outcome(before,after,[1],2)['other_regressions'],[3])
        after[3] = 90,2,2
        after[2] = 539,0,1
        self.assertFalse(repair.outcome(before,after,[1],2)['passes'])


if __name__=='__main__':
    unittest.main()
