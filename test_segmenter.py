import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import segmenter as s

class PipelineTests(unittest.TestCase):
    def args(self,*extra):
        return s.make_parser().parse_args(["dummy.wav",*extra])

    def test_rms_segment_merge_and_separate(self):
        sr=16000
        y=np.zeros(7*sr,dtype=np.float32)
        # Two activity bursts separated by a long silence; internal gap < .8s.
        for a,b in ((.5,1.2),(1.5,2.5),(4.5,5.5)):
            y[int(a*sr):int(b*sr)]=.4
        spans,threshold=s.rms_segments(y,sr,self.args())
        self.assertEqual(len(spans),2)
        self.assertGreater(threshold,0)
        self.assertLess(spans[0][0],.5)
        self.assertGreater(spans[0][1],2.5)
        self.assertLess(spans[0][1],spans[1][0])

    def test_silence(self):
        self.assertEqual(s.rms_segments(np.zeros(16000,dtype=np.float32),16000,self.args()),([],None))

    def test_structured_and_uncertain_matching(self):
        targets=[dict(id="1",sentence="Diga casa lentamente.",target="casa",following="lentamente",frame="diga"),
                 dict(id="2",sentence="Diga caspa lentamente.",target="caspa",following="lentamente",frame="diga")]
        self.assertEqual(s.classify("Diga caspa lentamente.",targets,self.args())["target_id"],"2")
        self.assertEqual(s.classify("",targets,self.args())["label"],"XXX")
        result=s.classify("casa lentamente",targets,self.args())
        self.assertEqual(result["label"],"Diga casa lentamente.")
        self.assertIn("CHECK_COMPLETENESS",result["status"])
        self.assertEqual(s.classify("casa",[],self.args())["label"],"casa")

    def test_full_sentence(self):
        t=[{"id":"x","sentence":"The red car stopped."},{"id":"y","sentence":"The green car stopped."}]
        self.assertEqual(s.classify("The green car stopped.",t,self.args())["target_id"],"y")

    def test_textgrid_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"x.TextGrid"
            s.write_textgrid(p,[dict(start_s=1,end_s=2,label='word "x"',asr="word",status="REVIEW")],3)
            text=p.read_text(encoding="utf-8-sig")
            self.assertIn('intervals: size = 3',text)
            self.assertIn('text = "word ""x"""',text)
            self.assertIn("xmax = 3.000000000",text)

    def test_end_to_end_segment_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"synth.wav"; out=Path(tmp)/"out"
            sr=16000; y=np.zeros(5*sr,dtype=np.float32)
            y[sr:2*sr]=.4; y[3*sr:4*sr]=.4
            sf.write(p,y,sr)
            args=s.make_parser().parse_args([str(p),"--segment-only","--output",str(out)])
            s.process(p,args,[],None)
            self.assertTrue((out/"synth_segments.TextGrid").is_file())
            self.assertTrue((out/"synth_segments.json").is_file())
            with self.assertRaises(FileExistsError):
                s.process(p,args,[],None)

if __name__=="__main__":
    unittest.main()
