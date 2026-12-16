"""Bilingual E4B with a fixed style demonstration from train_teacher_v1 (no adapter)."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import lite_v5 as pivot
from research.lite_v5 import MODEL, SHA, SIZE, verify, Local, PROFILES, digest, FAIL

# Two scenes from the published training corpus, not selected per input.
DEMO = (
    ('先生、ここ、右手だけで弾くんですか？','Thưa cô, chỗ này chỉ dùng tay phải để đàn thôi ạ?'),
    ('左手は休みよ。四小節だけね。','Tay trái nghỉ nhé. Chỉ bốn ô nhịp thôi.'),
    ('その間、何をすればいいですか？','Trong lúc đó, em nên làm gì ạ?'),
    ('拍を数えて。寝ないでよ。','Đếm nhịp đi. Đừng có ngủ đấy.'),
    ('雪だるまの鼻、どこにやったの？','Em để cái mũi của người tuyết đâu rồi?'),
    ('冷蔵庫に戻したよ、姉ちゃん。','Em cất lại vào tủ lạnh rồi, chị ạ.'),
    ('にんじんなら、もう一本あるでしょ。','Nếu là cà rốt thì vẫn còn một củ nữa mà.'),
    ('でも、あれが一番まっすぐだったんだ。','Nhưng củ đó là củ thẳng nhất rồi.'),
)


def guided(rows, terms, memory, gloss, profile):
    messages = pivot.render(rows,terms,memory,gloss,'context')
    examples = '\n'.join(f'{jp} → {vi}' for jp,vi in DEMO)
    messages[0]['content'] += ('\nVí dụ về cách dùng tiếng Việt khi dịch hai cảnh khác, không chép lại:\n'
                               + examples + '\nHết ví dụ. Giữ đúng quan hệ nhân vật của cảnh mới.')
    if profile == 'context':
        messages[1]['content'] = ('Đọc lời thoại như một đoạn hội thoại liền mạch. Đừng bê cấu trúc câu tiếng Anh vào tiếng Việt. '
                                  'Dùng đúng nghĩa động từ và từ ghép theo tình huống. Không đổi người chủ động thành người bị tác động. '
                                  'Không thêm chủ ngữ vào câu bỏ lửng. Giữ cách nói thân mật, dí dỏm hoặc trang trọng tùy nhân vật.\n'
                                  + messages[1]['content'])
    return messages


class Engine(pivot.Engine):
    def block(self, rows, terms, memory, profile):
        en = pivot.bridge(rows,terms)
        if profile == 'context':
            # Preserve role transitions without guessing character names or genders.
            turns = '; '.join(f'{i}: {r.speaker} to {r.listener}' for i,r in enumerate(rows,1)
                              if r.speaker!='-' and r.listener!='-')
            if turns:
                en[1]['content'] = ('Vietnamese speaking roles by line (self to addressee, not names). '
                                    'Use them only for tracking turns, not for the wording: '+turns+'\n'+en[1]['content'])
        gloss = self.call(en,rows,'bridge',768 if profile=='context' else 512)
        if not gloss:
            gloss = self.call(pivot.bridge(rows,terms),rows,'retry')
        result = self.call(guided(rows,terms,memory,gloss,profile),rows,'style')
        if result and not any(line==vi and r.source!=jp for line,r in zip(result,rows,strict=True) for jp,vi in DEMO):
            return result
        return self.call(pivot.render(rows,terms,memory,gloss,'context'),rows,'bilingual') or pivot.base.Engine.block(self,rows,terms,memory,'direct')


def run(model, sources, out):
    out.mkdir(parents=True,exist_ok=True)
    with Local(verify(model)) as runtime:
        runtime.start()
        for src in sources:
            dest = out/(src.stem+'.pred.json')
            if dest.exists():
                raise FileExistsError(dest)
            data = dict(model_sha256=SHA, inputs_sha256=digest(src), code_sha256=digest(__file__),
                        base_sha256=digest(pivot.base.__file__), helper_sha256=digest(Path(__file__).with_name('lite_v2.py')),
                        pivot_sha256=digest(pivot.__file__), outputs=[])
            for i,scene in enumerate(json.loads(src.read_text('utf-8-sig')),1):
                pair = dict(group=scene['group'])
                for profile in PROFILES:
                    engine = Engine(runtime,profile)
                    start = time.monotonic()
                    lines = engine.translate(scene['text'],scene.get('glossary','')).splitlines()
                    if len(lines) != len(scene['text'].splitlines()):
                        raise ValueError('Mismatched lines')
                    pair[profile] = dict(lines=lines,seconds=round(time.monotonic()-start,2),trace=engine.trace)
                    print(src.name,i,profile,pair[profile]['seconds'],lines.count(FAIL),flush=True)
                data['outputs'].append(pair)
            with dest.open('x',encoding='utf8',newline='\n') as f:
                json.dump(data,f,ensure_ascii=False,indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--source', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.model,args.source,args.out)
