"""Regression tests for contradictory annotation pairs and alarm eligibility."""
import unittest
import numpy as np
from audit_labels import audit_annotations, is_negative


def row(sid, label):
    return {'shape_id': sid, 'affordance': ['action'], 'semantic class': 'fixture',
            'data_info': {'label': np.array([label])}}


class AnnotationAuditTests(unittest.TestCase):
    def test_conflict_is_unknown_not_a_negative_or_a_dropped_object(self):
        full = [row('conflict', 1), row('negative', 1), row('positive', 0)]
        partial = [row('conflict', 0), row('negative', 1), row('positive', 1)]
        presence, conflicts, details, audit = audit_annotations(full, partial, ['action'])
        self.assertEqual(set(presence), {'conflict', 'negative', 'positive'})
        self.assertFalse(is_negative(presence, conflicts, 'conflict', 0))
        self.assertTrue(is_negative(presence, conflicts, 'negative', 0))
        self.assertFalse(is_negative(presence, conflicts, 'positive', 0))
        self.assertEqual(audit['negative_objects_by_action']['action'], 1)
        self.assertEqual(details[0]['shape_id'], 'conflict')
        self.assertEqual(details[0]['partial_positive_points'], 1)

    def test_any_partial_view_can_contradict_the_reference(self):
        _, conflict, details, _ = audit_annotations([row('x', 1)], [row('x', 1), row('x', 0)], ['action'])
        self.assertTrue(conflict['x'][0])
        self.assertEqual(len(details), 1)

    def test_absent_partial_view_does_not_make_a_full_positive_negative(self):
        full, conflicts, details, _ = audit_annotations([row('x', 0)], [row('x', 1)], ['action'])
        self.assertFalse(is_negative(full, conflicts, 'x', 0))
        self.assertEqual(details, [])

    def test_missing_or_misaligned_references_fail(self):
        with self.assertRaises(ValueError):
            audit_annotations([row('x', 1)], [row('different', 1)], ['action'])
        wrong = row('x', 1)
        wrong['affordance'] = ['wrong']
        with self.assertRaises(ValueError):
            audit_annotations([row('x', 1)], [wrong], ['action'])


if __name__ == '__main__':
    unittest.main()
