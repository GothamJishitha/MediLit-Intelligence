import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
from answer_generator import decompose_question
from evidence_auditor import verify_claims, detect_contradictions

class SprintTests(unittest.TestCase):
    def test_models_and_datasets_decompose(self):
        parts=decompose_question("Which models are used for brain tumor segmentation and what datasets are used to evaluate them?")
        self.assertGreaterEqual(len(parts),2)
    def test_verifier_flags_unsupported_number(self):
        ev=[{'title':'Study A','page_number':2,'text':'The model achieved 90% accuracy on the test dataset.'}]
        result=verify_claims('The model achieved 99% accuracy.',ev)
        self.assertEqual(result['unsupported_count'],1)
    def test_contradiction_detector_flags_numeric_candidate(self):
        ev=[
          {'title':'Study A','page_number':1,'text':'The model accuracy was 90% in the brain tumor test dataset.'},
          {'title':'Study B','page_number':2,'text':'The model accuracy was 80% in the brain tumor test dataset.'}
        ]
        rows=detect_contradictions(ev)
        self.assertTrue(any('POTENTIAL NUMERICAL CONFLICT' in x['classification'] for x in rows))

if __name__=='__main__': unittest.main()
