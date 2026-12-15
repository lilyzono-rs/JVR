import unittest
from protocol import Line,glossary,prompt,spans,split_line
from runner import Engine,FAIL,parse_numbered,parse_numbered_clean
from types import SimpleNamespace

class Fake(Engine):
    def __init__(self,fn):self.trace=[];self.variant='roles';self.fn=fn;self.llm=SimpleNamespace(start=lambda:None)
    def completion(self,p,n):return self.fn(p,n),'stop'

class Tests(unittest.TestCase):
    def test_roles(self):
        rows=[split_line('[anh/em] またね。'),split_line('[em/anh] 凪！')]
        self.assertEqual(rows[0],Line('またね。','anh','em'))
        p=prompt(rows,'凪=Nagi; 葵=Aoi')
        self.assertIn('2: em/anh',p);self.assertIn('Name: 凪 = Nagi',p);self.assertNotIn('Aoi',p);self.assertTrue(p.endswith('またね。\n凪！'))
    def test_groups(self):
        for n in range(1,51):
            rows=[Line('話'*((i%5)*8+1),'tớ','cậu') for i in range(n)]
            got=list(spans(rows));self.assertEqual([i for a,b in got for i in range(a,b)],list(range(n)))
            self.assertTrue(all(1<=b-a<=6 for a,b in got))
    def test_blank_lines(self):
        x=Fake(lambda p,n:'\n'.join(['Vâng.']*n))
        self.assertEqual(x.translate('はい。\n\n\nはい。'),'Vâng.\n\n\nVâng.')
    def test_retry(self):
        x=Fake(lambda p,n:'Vâng.' if n==1 and p.endswith('はい。') else '原文')
        self.assertEqual(x.translate('はい。\nいいえ。'),'Vâng.\n'+FAIL)
        self.assertEqual([r['valid'] for r in x.trace],[False,True,False])
    def test_glossary_validation(self):
        self.assertEqual(glossary('凪=Nagi；冒険者=Mạo hiểm giả'),{'凪':'Nagi','冒険者':'Mạo hiểm giả'})
        with self.assertRaises(ValueError):glossary('凪=Nagi; 凪=Lặng')
    def test_gemma_prompt(self):
        p=prompt([Line('凪！','em','anh'),Line('はい。','anh','em')],'凪=Nagi; 葵=Aoi','g4_fast')
        self.assertIn('Return exactly 2 numbered lines',p)
        self.assertIn('Names: 凪 = Nagi',p)
        self.assertNotIn('Aoi',p)
        self.assertTrue(p.endswith('1 [speaker="em", listener="anh"]: 凪！\n2 [speaker="anh", listener="em"]: はい。'))
    def test_gemma_parser(self):
        raw='<think>discard</think><|thought|>discard<|/thought|>1| Vâng.\n2| Được.'
        self.assertEqual(parse_numbered(raw,2),['Vâng.','Được.'])
        for bad in ('1| 原文','2| Vâng.','1| Vâng.\n1| Được.', '1| <think>Vâng.', '1| <|/thought|>Vâng.', 'Vâng.'):
            self.assertIsNone(parse_numbered(bad,1),bad)
    def test_gemma_retry(self):
        x=Fake(lambda p,n:'1| Vâng.' if n==1 and p.endswith('はい。') else '1| 原文')
        x.variant='g4_fast'
        self.assertEqual(x.translate('はい。\nいいえ。'),'Vâng.\n'+FAIL)
        self.assertEqual([r['valid'] for r in x.trace],[False,True,False])
    def test_think_prompt_and_windows(self):
        rows=[Line('あ'*60+'。','em','anh') for _ in range(10)]
        self.assertEqual(list(spans(rows,maximum=12,max_chars=1200)),[(0,10)])
        self.assertGreater(len(list(spans(rows))),1)
        p=prompt(rows,{},'g4_think768')
        self.assertIn('Never invent an unsupported material, place, or occupation.',p)
        self.assertIn('10 [speaker="em", listener="anh"]:',p)
    def test_think_parser(self):
        self.assertEqual(parse_numbered_clean('<think>note</think>\n```vi\n1| Dạ.\n\n2| Được.\n```',2),['Dạ.','Được.'])
        for bad in ('<think>\n1| Dạ.','An explanation\n1| Dạ.','```\n1| Dạ.','1| 原文','2| Dạ.'):
            self.assertIsNone(parse_numbered_clean(bad,1))
    def test_think_fallback_once(self):
        reqs=[]
        def request(path,payload):
            self.assertEqual(path,'/v1/chat/completions')
            reqs.append(payload)
            if len(reqs)==1:
                return {'choices':[{'message':{'content':''},'finish_reason':'length'}],'usage':{'completion_tokens':850}}
            return {'choices':[{'message':{'content':'1| Dạ.'},'finish_reason':'stop'}]}
        e=Engine.__new__(Engine);e.variant='g4_think768';e.trace=[];e.llm=SimpleNamespace(request=request)
        self.assertEqual(e.block([Line('はい。')],''),['Dạ.'])
        self.assertEqual(len(reqs),2)
        self.assertEqual(reqs[0]['reasoning_budget_tokens'],768)
        self.assertTrue(reqs[0]['chat_template_kwargs']['enable_thinking'])
        self.assertFalse(reqs[1]['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(e.trace[0]['fallback'],'fast')
        self.assertEqual(e.variant,'g4_think768')
    def test_en2vi_prompt(self):
        rows=[Line('Wait, Alex!','em','anh'),Line('Of course.','anh','em')]
        expected=prompt(rows,'Alex=Á Lịch','g4_en2vi')
        self.assertIn('Translate the English manga or comic dialogue',expected)
        self.assertIn('Names: Alex = Á Lịch',expected)
        self.assertIn('1 [speaker="em", listener="anh"]: Wait, Alex!',expected)
        self.assertEqual(expected,prompt(rows,'Alex=Á Lịch','g4_en2vi_fast'))
        self.assertNotIn('Japanese',expected)
        ja=prompt(rows,{},'g4_think768')
        self.assertIn('Translate the Japanese manga bubbles below',ja)
        self.assertNotIn('English manga or comic',ja)
    def test_en2vi_fallback_stays_english(self):
        payloads=[]
        def request(path,payload):
            payloads.append(payload)
            if len(payloads)==1:
                return {'choices':[{'message':{'content':''},'finish_reason':'length'}],'usage':{'completion_tokens':850}}
            return {'choices':[{'message':{'content':'1| Dạ.'},'finish_reason':'stop'}]}
        e=Engine.__new__(Engine);e.variant='g4_en2vi';e.trace=[];e.llm=SimpleNamespace(request=request)
        self.assertEqual(e.block([Line('Yes.')],''),['Dạ.'])
        self.assertEqual(len(payloads),2)
        self.assertEqual(payloads[0]['reasoning_budget_tokens'],768)
        self.assertFalse(payloads[1]['chat_template_kwargs']['enable_thinking'])
        for p in payloads:
            self.assertIn('English-to-Vietnamese',p['messages'][0]['content'])
            self.assertIn('English bubbles:',p['messages'][1]['content'])
        self.assertEqual(e.variant,'g4_en2vi')
if __name__=='__main__':unittest.main()
