"""Tests of grouping, pilot anchoring and deterministic held-out selection; no downloads."""
import copy
import unittest
from prepare_openmoji_full import assign_splits

class SplitTests(unittest.TestCase):
    def rows(self):
        return [{'id':f'{i:04X}','family':f'name{i}','base_family':f'base{i}','pixel_sha256':f'pixel{i}'} for i in range(40)]
    def test_related_groups_and_pilot_anchor(self):
        rows=self.rows()
        rows[1]['base_family']=rows[0]['base_family']
        rows[2]['pixel_sha256']=rows[3]['pixel_sha256']
        edges=[{'a':rows[4]['id'],'b':rows[5]['id']}]
        report=assign_splits(rows,edges,{rows[0]['id']})
        self.assertEqual(rows[0]['split'],'train');self.assertEqual(rows[1]['split'],'train')
        self.assertEqual(rows[2]['split'],rows[3]['split'])
        self.assertEqual(rows[4]['split'],rows[5]['split'])
        self.assertEqual(report['actual_validation'],4)
        self.assertEqual(len(rows),40)  # Duplicate design IDs retained, never removed.
    def test_order_independent(self):
        rows=self.rows(); reverse=list(reversed(copy.deepcopy(rows)))
        assign_splits(rows,[],{'0000'});assign_splits(reverse,[],{'0000'})
        self.assertEqual({r['id']:r['split'] for r in rows},{r['id']:r['split'] for r in reverse})
    def test_indivisible_groups_report_closest_count(self):
        rows=self.rows()
        for r in rows: r['base_family']='all_related'
        report=assign_splits(rows,[],{'0000'})
        self.assertEqual(report['actual_validation'],0)
        self.assertTrue(all(r['split']=='train' for r in rows))

if __name__=='__main__': unittest.main()
