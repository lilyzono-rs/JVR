"""Local and reproducible Japanese-to-Vietnamese role evaluation."""
import argparse
import ast
import base64
import io
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request

ROLES = re.compile(r"(?<!\w)(anh|em|chị|tớ|cậu|mình|tôi|bạn)(?!\w)", re.I)
DRIFT = re.compile(r"(?<!\w)(cháu|chú|ông|bà|tao|mày|ngươi|thầy|cô|con)(?!\w)", re.I)
LABELS = ["Souta", "Nagi", "friend", "group", "unknown"]
MODES = ["dialogue", "thought", "caption", "uncertain"]
JP_CUES = [
    (re.compile(r"です|ます|でしょうか|ください|ません"), "lời nói lịch sự"),
    (re.compile(r"俺|頼む|くれ[?!]?$|だろう|だよ|じゃねえ|ぞ[?!]?$"), "lời nói thân mật hoặc tự nhủ"),
    (re.compile(r"彼女|彼氏|のだろうか|わけない|気がする|なんだろう|だよな$"), "có thể là suy nghĩ hoặc nhắc người ngôi ba"),
]
PROFILE = """Dịch truyện After Saving Ice Princess sang tiếng Việt tự nhiên.
Nhân vật: 蒼太 / 蒼太君 là Souta, 凪 / 東雲 là Nagi. Souta xưng anh, gọi Nagi là em hoặc Nagi. Nagi trò chuyện với Souta xưng em, gọi anh hoặc Souta. Với bạn bè ngang hàng thì dùng tớ/cậu nếu hợp cảnh. Trong độc thoại, nhân vật tự xưng mình hoặc lược chủ ngữ tự nhiên.
Xác định ai thực hiện hành động và ai được hỏi/nhờ trong từng bóng. Một người có thể nói ở nhiều bóng liền. Khi bóng nối giữa câu, giữ ngôi của câu đang dang dở. Dùng cách nói thông thường của bản dịch tiếng Việt, giữ nguyên tên và ý của từng khóa. Giữ lời dẫn ở ngôi thứ ba. Với phản ứng ngắn kiểu もちろんです, え, はい, đừng tự ý chèn vai gọi không có trong câu. Dùng 'ạ' vừa phải để giữ độ lịch sự. Chỉ trả JSON, mỗi khóa đầu vào có đúng một giá trị là bản dịch ngắn."""
PLAN_PROMPT = """Phân tích vai trong các bóng thoại manga từ đầu trang đến cuối trang. Souta (蒼太) là nam, Nagi (凪/東雲) là nữ. Hai người thường trò chuyện thân thiết, Nagi hay dùng thể lịch sự với Souta, Souta thường nói tự nhiên với Nagi. 俺 thường là Souta. Khi nói 蒼太君 hoặc 凪 hãy xác định đó là tên được gọi hay người được nhắc. Tiếng Nhật thường lược chủ ngữ: nhận diện người xin, người trả lời và ai thực hiện hành động dựa vào các bóng kề. Khi độc thoại nghĩ về đối phương, đánh dấu thought, thay vì thoại trực tiếp. Một nhân vật có thể nói liên tục nhiều bóng. Chỉ chọn unknown khi thật sự khó phân biệt. Mỗi mã bóng trả đúng speaker, listener và mode; không dịch."""
ROLE_EXAMPLES = """Ví dụ cách giữ vai:
- Souta nhờ Nagi làm giúp: chủ thể nhờ là anh. Nagi đáp lịch sự: em đồng ý, hoặc 'Tất nhiên rồi ạ.'
- Nagi nhờ Souta hoặc bảo Souta làm gì: người thực hiện là anh. Nếu Nagi hỏi về bản thân, người thực hiện là em.
- Souta tự nhủ về Nagi: mình / cô ấy / Nagi. Tránh đọc suy nghĩ của Souta như Nagi đang nói.
- Hai bóng chung một câu nên chia phần dịch theo phần nghĩa, giữ đại từ được nhắc từ bóng bên cạnh.
- Khi bản dịch thân mật cần nhắc chủ thể hoặc người nhận, dùng đại từ tương ứng với vai. Lời hỏi, hứa, tự nhận lỗi, khen và nhờ là các chỗ cần xem kỹ nếu tiếng Nhật lược người nói hoặc người nghe."""
EXPLICIT = """Ưu tiên ngôi xưng kiểu bản dịch manga Việt. Tiếng Nhật lược chủ ngữ rất nhiều. Nếu là lời hỏi nhắm tới ai, lời nhận cảm xúc, lời nói về việc mình sẽ làm, lời xin lỗi hay từ chối, hãy khôi phục chủ ngữ hoặc người được nhắm đến bằng anh/em/mình phù hợp khi tiếng Việt đọc tự nhiên. Khi lời thoại có đủ chủ ngữ rồi, tránh chèn thêm tiếng gọi. Độc thoại giữ ngôi tự kể, lời nhắc đến bạn gái ở ngôi thứ ba. Các mẩu câu nối từ cùng bóng phải giữ chung hướng xưng hô. Tất cả câu đích dùng chữ Việt và tên riêng đã phiên sang chữ Latin, giữ nguyên số bóng thoại."""
LOCALIZATION = """Translate as a professional Vietnamese manga localizer. Preserve what is asserted, implied or left unsaid in every bubble, including fragments, guesses, modality and negation. Read the page in key order as one exchange, then write one short Vietnamese string per key. Restore the subject that native Vietnamese needs in a full clause (ask what is happening to whom, who volunteers, promises, thanks, or declines). Distinguish the speaker from the subject: a polite question often has its listener as the subject, while a polite statement can describe either speaker or listener. The comparison ～と同じくらい describes the omitted subject relative to ～, not the other way around. Translate a named reference as a name, even when it refers to the listener. If a short imperative naturally starts with the verb, do not tack on a pronoun just to address someone. Do not repeat a subject already spoken in the previous fragment of the same sentence. In a warm exchange a couple's inclusive 'we' can be 'chúng mình'. Use 'con trai' or 'chàng trai' for 男の子 in this age group. Do not invent pet names, honorifics or social relationships. A thought about the other person can use their name; it need not directly address them. Write natural dialogue. Output only the requested JSON in Vietnamese."""
RESOLVE = """Reconstruct the exchange before inferring the speech roles. For each bubble, carry over the topic of the question or proposal that the characters are replying to. E.g. a reply 'X is fine' about where the speaker will do something means 'SPEAKER can do that on/at X', so recover the actual verb and actor. An ellipsis such as 'then where ...' inherits both the action and the person from the question under discussion. Distinguish a suggestion to the listener (～ますか can ask them what they will/want to do) from an offer to act (～ましょうか), and distinguish who performs the verb from who receives the benefit. With 私と in a comparative expression, 私 is the speaker and the comparison standard, while the omitted actor can be the listener. For each meaning string write a brief English gloss that names the actor and object instead of ambiguous I/you; keep conditions, tense, comparison direction and negation. Verify uncertain speaker labels against the speech balloon tail and the reply pattern."""
def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

def words(text):
    return tuple(m[0].casefold() for m in ROLES.finditer(text or ""))

def drift(text):
    return tuple(m[0].casefold() for m in DRIFT.finditer(text or ""))

def parse(raw, keys):
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.S | re.I).strip()
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) and set(data) == set(keys) else None

def schema(keys, prop):
    return {"type":"object", "properties":dict.fromkeys(keys, prop),
            "required":list(keys), "additionalProperties":False}

PLAN_FIELDS = {"speaker":{"type":"string","enum":LABELS},"listener":{"type":"string","enum":LABELS},
               "mode":{"type":"string","enum":MODES}}
PLAN_PROP = {"type":"object","properties":PLAN_FIELDS,"required":list(PLAN_FIELDS),"additionalProperties":False}
DETAIL_FIELDS = {**PLAN_FIELDS, "subject":{"type":"string","enum":LABELS},
                 "meaning":{"type":"string"}}
DETAIL_PROP = {"type":"object","properties":DETAIL_FIELDS,"required":list(DETAIL_FIELDS),"additionalProperties":False}

def add_experiment_paths(cli):
    cli.add_argument("--data-dir", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, default=Path("runs/jvr-role-local"))


def add_engine_options(cli):
    cli.add_argument("--server", type=Path, required=True, help="Path to the llama-server executable")
    cli.add_argument("--device", default="Vulkan1", help="llama-server device name")


class LocalEngine:
    def __init__(self, model, *, server, device, output_dir, mmproj=None, adapter=None, ctx=7168):
        self.model, self.mmproj, self.adapter, self.ctx = model, mmproj, adapter, ctx
        self.server = server.resolve()
        self.device = device
        self.output_dir = output_dir

    def __enter__(self):
        with socket.socket() as bind:
            bind.bind(("127.0.0.1",0))
            self.port = bind.getsockname()[1]
        self.token = secrets.token_hex(24)
        log = self.output_dir / f"{self.model.stem}.server.log"
        self.log = log.open("ab")
        opts = [str(self.server), "-m", str(self.model), "--device", self.device, "-ngl", "99",
                "-c", str(self.ctx), "-np", "1", "--host", "127.0.0.1", "--port", str(self.port),
                "--offline", "--cors-origins", "localhost", "--api-key", self.token,
                "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
        if self.mmproj:
            opts += ["--mmproj", str(self.mmproj), "--image-max-tokens", "1024"]
        if self.adapter:
            opts += ["--lora", str(self.adapter)]
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
        try:
            self.process = subprocess.Popen(opts, stdout=self.log, stderr=subprocess.STDOUT, creationflags=flags)
        except OSError:
            self.log.close()
            raise
        until = time.monotonic() + 90
        while time.monotonic() < until and self.process.poll() is None:
            try:
                if self.request("/health").get("status") == "ok":
                    print(f"GPU engine ready · {self.model.name} · context {self.ctx}", flush=True)
                    return self
            except (OSError, ValueError):
                time.sleep(0.8)
        self.__exit__(None,None,None)
        raise RuntimeError(f"Runtime did not become ready. See {log}.")

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()

    def request(self, path, data=None):
        headers = {"Authorization":"Bearer " + self.token}
        if data is not None:
            headers["Content-Type"]="application/json"
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
                                     data=dump(data).encode() if data is not None else None,headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=190 if data is not None else 2) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if data is None:
                raise
            detail = exc.read(800).decode("utf-8","replace")
            raise RuntimeError(f"Local inference HTTP {exc.code}: {detail}") from None

    def chat(self, system, content, keys, *, plan=False, examples=(), thinking=False):
        messages = [{"role":"system","content":system}]
        for before,after in examples:
            messages.extend([{"role":"user","content":before},{"role":"assistant","content":after}])
        messages.append({"role":"user","content":content})
        prop = DETAIL_PROP if plan == "detailed" else PLAN_PROP if plan else {"type":"string"}
        limit = min(1600,max(280,90*len(keys))) if plan else min(950,max(120,39*len(keys)+56))
        budget = 480 if thinking is True else thinking
        if budget:
            limit += budget + 100
        payload={"messages":messages,"temperature":0,"max_tokens":limit,"seed":4126,
                 "chat_template_kwargs":{"enable_thinking":bool(thinking)},
                 "response_format":{"type":"json_schema","json_schema":{"name":"output","strict":True,"schema":schema(keys, prop)}}}
        if budget:
            payload["reasoning_budget_tokens"] = budget
        data = self.request("/v1/chat/completions",payload)
        msg = data["choices"][0]["message"]
        raw = msg.get("content") or ""
        return parse(raw,keys), raw, data["choices"][0].get("finish_reason")

def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())

def ngrams(text):
    return {text[i:i+n] for n in (2,3) for i in range(len(text)-n+1)}

def examples_for(sources, train):
    choices = []
    pairs = [(normalize(ja),ja,row["vi"][k]) for row in train for k,ja in row["ja"].items()]
    for key, ja in sources.items():
        cleaned = normalize(ja)
        if len(cleaned) < 4:
            continue
        terms=ngrams(cleaned)
        best=None
        for norm, src, target in pairs:
            if len(norm) < 4:
                continue
            tokens=ngrams(norm)
            score=2*len(terms & tokens) / max(1,len(tokens)+len(terms))
            if best is None or score > best[0]:
                best=(score,src,target)
        if best and best[0] >= 0.15:
            choices.append(best)
    choices.sort(reverse=True)
    selected = []
    seen=set()
    for _,ja,vi in choices:
        if ja in seen:
            continue
        selected.append((ja,vi))
        seen.add(ja)
        if len(selected)==7:
            break
    return selected

def scene_examples(sources, train, count=2):
    wanted = ngrams(" ".join(normalize(ja) for ja in sources.values()))
    def similarity(row):
        terms = ngrams(" ".join(normalize(ja) for ja in row["ja"].values()))
        return len(wanted & terms) / max(1, min(len(wanted), len(terms)))

    pages = sorted(train, key=similarity, reverse=True)[:count]
    return [(dump(page["ja"]), dump(page["vi"])) for page in pages]

def format_plan(plan):
    lines = []
    for key, label in plan.items():
        if not isinstance(label,dict) or not label.keys() >= PLAN_FIELDS.keys():
            continue
        direction = f"{key}: {label['speaker']} → {label['listener']} ({label['mode']})"
        if label.get("meaning"):
            direction += f". Chủ thể hành động: {label['subject']}. Ý: {label['meaning']}"
        lines.append(direction)
    return "\n".join(lines)

def with_image(page_input, image):
    return [{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(image).decode()}},
            {"type":"text","text":page_input}]

def alignment_map(data_dir):
    tree=ast.parse((data_dir/"prepare_colab.py").read_text(encoding="utf-8-sig"))
    align={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ("training","validation","testing"):
            for name,pairs in ast.literal_eval(n.value).items():
                align[name] = {f"B{i:03}":[int(v) for v in pair.split(":")[0].split("+")]
                               for i,pair in enumerate(pairs.split(),1)}
    extra = data_dir / "prepare_role_v2.py"
    if extra.is_file():
        extra_tree = ast.parse(extra.read_text(encoding="utf-8-sig"))
        for node in ast.walk(extra_tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "extra_spec" for t in node.targets):
                for name,(pairs, _) in ast.literal_eval(node.value).items():
                    align[name] = {f"B{i:03}":[int(pair.split(":")[0])] for i,pair in enumerate(pairs.split(),1)}
    align["ch24-2-p003"] = {f"B{i:03}":[i] for i in range(2,13)}
    return align

def rendered_image(data_dir, surrounding, alignments, page_id, keys, font_path):
    from PIL import Image, ImageDraw, ImageFont
    files=list(data_dir.glob("ocr-*/"+page_id+".webp"))
    indices=alignments.get(page_id)
    if not files or not indices or set(keys)-set(indices):
        raise ValueError(f"Missing source image or bubble alignment for {page_id}")
    ocr=surrounding[page_id]
    with Image.open(files[0]) as page:
        page.thumbnail((850,1175))
        im=page.convert("RGB")
    draw=ImageDraw.Draw(im)
    font=ImageFont.truetype(str(font_path),19) if font_path else ImageFont.load_default(size=19)
    for key in keys:
        for i in indices[key]:
            rect=ocr[i-1]["source"]
            x0,y0,x1,y1=(int(rect[k]*(im.width if k in ("left","right") else im.height)) for k in ("left","top","right","bottom"))
            draw.rectangle((x0,y0,x1,y1),outline="#036ac4",width=2)
            draw.rectangle((max(0,x0-36),max(0,y0-21),max(44,x0+8),max(20,y0)),fill="#036ac4")
            draw.text((max(1,x0-35),max(0,y0-22)),key,fill="white",font=font)
    buf=io.BytesIO()
    im.save(buf,format="JPEG",quality=87)
    return buf.getvalue()

def nearby_dialogue(page_id, pages):
    chapter, number = page_id.rsplit("-p", 1)
    number = int(number)
    nearby = []
    for distance in (-2, -1, 1):
        page = pages.get(f"{chapter}-p{number + distance:03d}", ())
        words = [bubble["ja"] for bubble in page if bubble["ja"].strip()]
        if words:
            label = "trang trước" if distance < 0 else "trang sau"
            nearby.append(f"{label} ({distance:+}): " + " / ".join(words))
    return "\n".join(nearby)

IMAGE_METHODS = {"vision", "vision-direct", "vision-story", "rich-story", "proofread", "reason-story", "resolve-story"}


def translate(engine, row, method, train, system_prompt, surrounding, history=(), image=None):
    source=row["ja"]
    text=dump(source)
    if method=="vanilla":
        return engine.chat(system_prompt,text,source),None
    if method in {"talk-history", "talk-history-profile", "talk-history-plan"}:
        cues = [f"{key}: {', '.join(found)}" for key, value in source.items()
                if (found := [hint for pattern, hint in JP_CUES if pattern.search(value)])]
        preamble = system_prompt + "\n" + ROLE_EXAMPLES
        if method != "talk-history":
            preamble += "\n" + PROFILE
        if method == "talk-history-plan":
            context = nearby_dialogue(row["id"], surrounding)
            plan_text = f"Các trang liền kề:\n{context}\n\nTrang đang dịch:\n{text}"
            guide, _, _ = engine.chat(PLAN_PROMPT, plan_text, source, plan=True, examples=history)
            if guide:
                preamble += "\nGợi ý vai dự đoán, đối chiếu với nguyên văn.\n" + format_plan(guide)
        if cues:
            preamble += "\nDấu hiệu trong câu Nhật:\n" + "\n".join(cues)
        return engine.chat(preamble,text,source,examples=history),None
    preamble=PROFILE+"\n"+ROLE_EXAMPLES
    guide = None
    if method in {"story", "vision-story", "rich-story", "scene-story", "hy-story", "proofread", "reason-story", "resolve-story"}:
        context = nearby_dialogue(row["id"], surrounding)
        if context:
            text = "Các trang kề dùng để xác định tình huống và hướng xưng hô:\n" + context + "\n\nJSON trang cần dịch:\n" + text
    if method == "vision-direct":
        text = with_image("Mã xanh trên ảnh tương ứng khóa JSON. Nhìn đuôi bóng. Nagi là cô gái tóc dài sáng màu thường có kẹp hoa, Souta tóc tối và ngắn. Phân biệt bóng thoại với độc thoại.\n"+text,image)
        return engine.chat(preamble,text,source),None
    if method in {"hy", "hy-story", "hy-default"}:
        user_prompt = "Translate ONLY the values of the Japanese JSON below into natural Vietnamese. Preserve keys and segment boundaries."
        if method != "hy-default":
            user_prompt += "\n[Translation preferences]\n" + PROFILE + "\n" + LOCALIZATION
        samples = examples_for(source,train) if method != "hy-default" else ()
        if samples:
            user_prompt += "\n[Style examples]\n" + "\n".join(f"{x} → {y}" for x,y in samples)
        return engine.chat("",user_prompt+"\n[Source Text]\n"+text,source),None
    richer = method in {"rich", "rich-story", "proofread", "reason-story", "resolve-story"}
    if method in {"roles","retrieve","vision","reason","story","vision-story","rich","rich-story","proofread","reason-story","resolve-story"}:
        pl_in = with_image("Mã xanh khớp khóa JSON. Nhìn đuôi bóng để xác định vai. Nagi là cô gái tóc dài sáng màu thường có kẹp hoa, Souta tóc tối và ngắn.\n"+text,image) if image else text
        plan_prompt = PLAN_PROMPT
        if richer:
            plan_prompt += " Xác định riêng chủ thể của hành động hoặc trạng thái (subject). Trường meaning diễn giải chính xác từng câu bằng tiếng Anh ngắn. Dùng tên làm chủ thể hoặc tân ngữ để xác định nghĩa, kể cả khi tiếng Nhật lược đi. Xem kỹ động từ chỉ ai làm cho ai, được ai cho phép, ai ở thế bị động. Nếu so sánh, giữ đúng người làm mốc so sánh."
        if method == "resolve-story":
            plan_prompt += "\n" + RESOLVE + " Determine who is present before assigning any direction. Nagi may use polite speech to classmates too; do not infer Souta as the listener from politeness alone. A group conversation and a private aside can coexist on one page. Only mark dialogue as private when the words or balloon support it."
        budget = 800 if method == "resolve-story" else method in {"reason", "reason-story"}
        guide,_,_ = engine.chat(plan_prompt,pl_in,source,plan="detailed" if richer else True,thinking=budget)
        if guide:
            preamble+="\nDự đoán người nói, người nghe và loại câu. Đối chiếu lại với tiếng Nhật nếu thấy mâu thuẫn.\n"+format_plan(guide)
    if method in {"retrieve","reason","story","vision-story","rich","rich-story","explicit","proofread","reason-story","resolve-story"}:
        samples=examples_for(source,train)
        if samples:
            preamble+="\nVí dụ văn phong từ các trang khác, chỉ dùng khi hợp ngữ cảnh.\n"+"\n".join(f"{x} → {y}" for x,y in samples)
    if richer or method=="explicit":
        preamble += "\n" + EXPLICIT
    if method in {"scene", "scene-story", "proofread", "reason-story", "reason-scene", "resolve-story"}:
        preamble += "\n" + LOCALIZATION
    if method == "resolve-story":
        preamble += "\nKhi câu Nhật nối tiếp câu hỏi về một người khác, giữ nguyên người và hành động được hỏi. Dịch lời tự nhận, đồng ý hoặc từ chối bằng ngôi phù hợp nếu câu đứng riêng cần chủ ngữ. Cặp anh/em dùng cho lời riêng giữa Souta và Nagi. Với nhóm bạn đồng trang lứa, cả Souta và Nagi có thể xưng tớ theo người nghe và hoàn cảnh."
    examples = scene_examples(source, train) if method in {"scene", "scene-story", "reason-scene"} else ()
    budget = 280 if method == "resolve-story" else method in {"reason", "reason-scene"}
    initial = engine.chat(preamble,text,source,examples=examples,thinking=budget)
    if method == "proofread" and initial[0]:
        edit_prompt = "Bạn biên tập đối chiếu thoại manga với nguyên văn Nhật. Sửa lỗi đảo người làm và người được nhắm tới, khôi phục thành phần xưng hô bị lược sai, giữ các câu đã đúng. Đọc cả trang. Phân biệt phần mở đầu câu với mẩu nối tiếp và xác định cụm so sánh quy chiếu về ai. Nếu nhãn dự đoán xung đột với câu Nhật hoặc mạch thoại, tin câu Nhật và mạch thoại. Chỉ trả JSON bản dịch đã soát.\n" + LOCALIZATION
        revision = engine.chat(edit_prompt,preamble+"\n\n"+text+"\n\nBản nháp Việt:\n"+dump(initial[0]),source)
        if revision[0]:
            return revision, guide
    return initial,guide

def main():
    cli=argparse.ArgumentParser()
    add_experiment_paths(cli)
    add_engine_options(cli)
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--mmproj",type=Path)
    cli.add_argument("--font",type=Path,help="TTF font for image bubble IDs")
    cli.add_argument("--adapter",type=Path)
    cli.add_argument("--methods",nargs="+",choices=("vanilla","profile","roles","retrieve","vision","vision-direct","reason","story","vision-story","explicit","rich","rich-story","scene","scene-story","proofread","hy","hy-story","hy-default","talk-history","talk-history-profile","talk-history-plan","reason-story","reason-scene","resolve-story"),default=["profile"])
    cli.add_argument("--split",choices=("valid","test","extra_test"),default="valid")
    cli.add_argument("--ctx",type=int,default=7168)
    cli.add_argument("--name",required=True)
    args=cli.parse_args()
    use_images = bool(IMAGE_METHODS.intersection(args.methods))
    if use_images and not args.mmproj:
        cli.error("image methods require --mmproj")
    data=json.loads((args.data_dir/"corpus-v2-bundle.json").read_text(encoding="utf-8"))
    surrounding=json.loads((args.data_dir/"ja-pages.json").read_text(encoding="utf-8"))
    alignments = alignment_map(args.data_dir) if use_images else {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dest=args.output_dir / f"{args.name}-{args.split}.json"
    scores={}
    with LocalEngine(args.model,server=args.server,device=args.device,output_dir=args.output_dir,
                     mmproj=args.mmproj,adapter=args.adapter,ctx=args.ctx) as engine:
        for method in args.methods:
            summary={"pages":len(data[args.split]),"valid":0,"pronoun_total":0,"pronoun_exact":0,"strict":0,"chau":0,"reference_no_pronoun":0,"added_pronoun":0}
            pages=[]
            history=[]
            last_page=None
            for row in data[args.split]:
                chapter, number = row["id"].rsplit("-p", 1)
                number = int(number)
                if last_page != (chapter, number - 1):
                    history.clear()
                image = rendered_image(args.data_dir, surrounding, alignments, row["id"], row["ja"], args.font) if method in IMAGE_METHODS else None
                (prediction,raw,finish),plan=translate(engine,{"id":row["id"],"ja":row["ja"]},method,data["train"],data["system_prompt"],surrounding,history[-2:],image=image)
                if prediction is not None and any(not isinstance(v,str) or not v.strip() for v in prediction.values()):
                    prediction=None
                summary["valid"] += prediction is not None
                if prediction:
                    history.append((dump(row["ja"]), dump(prediction)))
                last_page = (chapter, number)
                for k, ref in row["vi"].items():
                    expected=words(ref)
                    actual=(prediction or {}).get(k,"")
                    if expected:
                        summary["pronoun_total"] += 1
                        same=words(actual)==expected
                        summary["pronoun_exact"] += same
                        summary["strict"] += same and drift(ref)==drift(actual)
                        summary["chau"] += drift(actual).count("cháu") > drift(ref).count("cháu")
                    else:
                        summary["reference_no_pronoun"] += 1
                        summary["added_pronoun"] += bool(words(actual))
                pages.append({"id":row["id"],"ja":row["ja"],"reference":row["vi"],"prediction":prediction,
                              "raw_if_invalid":raw if prediction is None else None,"finish":finish,"plan":plan})
                scores[method]={"metrics":summary,"outputs":pages}
                dest.write_text(json.dumps(scores,ensure_ascii=False,indent=2),encoding="utf-8")
                print(method,row["id"],"JSON OK" if prediction is not None else "JSON INVALID",
                      f"{summary['pronoun_exact']}/{summary['pronoun_total']}",flush=True)
            print(method,summary,flush=True)

if __name__=="__main__":
    main()
