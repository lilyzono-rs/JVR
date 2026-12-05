use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PronounRegister {
    ToCau,
    TaoMay,
    AnhEm,
    ChiEm,
    ConChaMe,
    ChauOngBa,
    ChauChuBacCo,
    ToiCau,
    ToiAnhChi,
    TaNguoi,
    ThanBeHa,
    TaiHaCacHa,
    ThayCoTro,
    SelfName,
    Neutral,
}

impl PronounRegister {
    pub const ALL: &'static [Self] = &[
        Self::ToCau,
        Self::TaoMay,
        Self::AnhEm,
        Self::ChiEm,
        Self::ConChaMe,
        Self::ChauOngBa,
        Self::ChauChuBacCo,
        Self::ToiCau,
        Self::ToiAnhChi,
        Self::TaNguoi,
        Self::ThanBeHa,
        Self::TaiHaCacHa,
        Self::ThayCoTro,
        Self::SelfName,
        Self::Neutral,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            Self::ToCau => "to-cau",
            Self::TaoMay => "tao-may",
            Self::AnhEm => "anh-em",
            Self::ChiEm => "chi-em",
            Self::ConChaMe => "con-cha-me",
            Self::ChauOngBa => "chau-ong-ba",
            Self::ChauChuBacCo => "chau-chu-bac-co",
            Self::ToiCau => "toi-cau",
            Self::ToiAnhChi => "toi-anh-chi",
            Self::TaNguoi => "ta-nguoi",
            Self::ThanBeHa => "than-be-ha",
            Self::TaiHaCacHa => "tai-ha-cac-ha",
            Self::ThayCoTro => "thay-co-tro",
            Self::SelfName => "self-name",
            Self::Neutral => "neutral",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ToCau => "tớ/mình – cậu",
            Self::TaoMay => "tao – mày",
            Self::AnhEm => "anh – em",
            Self::ChiEm => "chị – em",
            Self::ConChaMe => "con – bố/mẹ",
            Self::ChauOngBa => "cháu – ông/bà",
            Self::ChauChuBacCo => "cháu – chú/bác/cô/dì",
            Self::ToiCau => "tôi – cậu",
            Self::ToiAnhChi => "tôi – anh/chị/cô/ông/ngài",
            Self::TaNguoi => "ta – ngươi/mi",
            Self::ThanBeHa => "thần/trẫm – bệ hạ/điện hạ",
            Self::TaiHaCacHa => "tại hạ/lão phu – các hạ/tiểu tử",
            Self::ThayCoTro => "em/trò/con – thầy/cô/sư phụ",
            Self::SelfName => "tự xưng tên/bé",
            Self::Neutral => "trung tính / lược chủ ngữ",
        }
    }

    pub fn is_strong_lockable(self) -> bool {
        !matches!(self, Self::Neutral | Self::SelfName)
    }
}

pub fn tokenize_vi_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut buf = String::new();
    for ch in text.chars() {
        if ch.is_alphabetic() {
            for lc in ch.to_lowercase() {
                buf.push(lc);
            }
        } else if !buf.is_empty() {
            words.push(std::mem::take(&mut buf));
        }
    }
    if !buf.is_empty() {
        words.push(buf);
    }
    words
}

fn has_any_word(words: &HashSet<&str>, candidates: &[&str]) -> bool {
    candidates.iter().any(|c| words.contains(c))
}

fn has_any_bigram(words: &[String], bigrams: &[(&str, &str)]) -> bool {
    words.windows(2).any(|w| {
        bigrams
            .iter()
            .any(|&(a, b)| w[0].as_str() == a && w[1].as_str() == b)
    })
}

pub fn classify_vi_registers(lines: &[&str]) -> Vec<PronounRegister> {
    let mut all_words = Vec::new();
    for line in lines {
        all_words.extend(tokenize_vi_words(line));
    }
    let word_set: HashSet<&str> = all_words.iter().map(String::as_str).collect();
    let mut found = Vec::new();

    if has_any_bigram(
        &all_words,
        &[
            ("bệ", "hạ"),
            ("điện", "hạ"),
            ("hạ", "thần"),
            ("vi", "thần"),
            ("thần", "thiếp"),
            ("hoàng", "thượng"),
        ],
    ) || has_any_word(&word_set, &["trẫm", "khanh", "thần"])
    {
        found.push(PronounRegister::ThanBeHa);
    }

    if has_any_bigram(
        &all_words,
        &[
            ("tại", "hạ"),
            ("các", "hạ"),
            ("lão", "phu"),
            ("tiền", "bối"),
            ("tiểu", "tử"),
            ("tiểu", "thư"),
            ("thiếu", "gia"),
        ],
    ) || has_any_word(&word_set, &["huynh", "đệ", "muội"])
    {
        found.push(PronounRegister::TaiHaCacHa);
    }

    if has_any_word(&word_set, &["tao", "mày", "đéo"])
        || has_any_bigram(&all_words, &[("bố", "mày")])
    {
        found.push(PronounRegister::TaoMay);
    }

    if has_any_word(&word_set, &["ngươi", "mi"])
        || (word_set.contains("ta") && !has_any_bigram(&all_words, &[("chúng", "ta")]))
    {
        found.push(PronounRegister::TaNguoi);
    }

    if has_any_word(&word_set, &["tớ", "cậu"])
        && !word_set.contains("tôi")
        && !word_set.contains("tao")
    {
        found.push(PronounRegister::ToCau);
    } else if word_set.contains("mình") && word_set.contains("cậu") {
        found.push(PronounRegister::ToCau);
    }

    if word_set.contains("tôi") && word_set.contains("cậu") {
        found.push(PronounRegister::ToiCau);
    }

    if has_any_word(&word_set, &["thầy", "sư phụ", "trò"])
        || has_any_bigram(&all_words, &[("sư", "phụ"), ("cô", "giáo"), ("thầy", "giáo")])
    {
        found.push(PronounRegister::ThayCoTro);
    }

    if word_set.contains("cháu") && has_any_word(&word_set, &["ông", "bà"]) {
        found.push(PronounRegister::ChauOngBa);
    } else if word_set.contains("cháu") && has_any_word(&word_set, &["chú", "bác", "cô", "dì"]) {
        found.push(PronounRegister::ChauChuBacCo);
    } else if has_any_word(&word_set, &["ông", "bà"]) && has_any_bigram(&all_words, &[("bà", "ơi"), ("ông", "ơi")]) {
        found.push(PronounRegister::ChauOngBa);
    }

    if word_set.contains("con") && has_any_word(&word_set, &["mẹ", "bố", "cha", "ba", "má"]) {
        found.push(PronounRegister::ConChaMe);
    } else if has_any_bigram(&all_words, &[("mẹ", "ơi"), ("bố", "ơi"), ("cha", "ơi")]) {
        found.push(PronounRegister::ConChaMe);
    }

    if word_set.contains("chị") && word_set.contains("em") {
        found.push(PronounRegister::ChiEm);
    } else if word_set.contains("chị") && !word_set.contains("tôi") && !word_set.contains("anh") {
        found.push(PronounRegister::ChiEm);
    }

    if word_set.contains("anh") && word_set.contains("em") {
        found.push(PronounRegister::AnhEm);
    } else if has_any_bigram(&all_words, &[("anh", "ơi"), ("em", "ơi")]) && !word_set.contains("tôi") {
        found.push(PronounRegister::AnhEm);
    }

    if word_set.contains("tôi")
        && has_any_word(&word_set, &["anh", "chị", "cô", "ông", "ngài", "bạn"])
    {
        found.push(PronounRegister::ToiAnhChi);
    }

    if has_any_word(&word_set, &["bé"]) {
        const PREFIX_GUARD: &[&str] = &["cậu", "cô", "em", "đứa", "thằng", "con", "nhỏ"];
        const SELF_VERBS: &[&str] = &[
            "được", "muốn", "thích", "không", "cũng", "sẽ", "đã", "biết", "vẽ", "ngoan", "đi",
            "làm", "ăn", "hứa", "xin",
        ];
        let mut is_self_name = false;
        for line in lines {
            let raw_words: Vec<&str> = line
                .split(|c: char| !c.is_alphabetic())
                .filter(|s| !s.is_empty())
                .collect();
            for (idx, &raw_tok) in raw_words.iter().enumerate() {
                if raw_tok.to_lowercase() != "bé" {
                    continue;
                }
                let prev_lower = idx.checked_sub(1).and_then(|i| raw_words.get(i)).map(|w| w.to_lowercase());
                if prev_lower
                    .as_deref()
                    .is_some_and(|p| PREFIX_GUARD.contains(&p))
                {
                    continue;
                }
                if let Some(&next_raw) = raw_words.get(idx + 1) {
                    let next_lower = next_raw.to_lowercase();
                    let next_is_cap = next_raw.chars().next().is_some_and(|c| c.is_uppercase());
                    if SELF_VERBS.contains(&next_lower.as_str()) || next_is_cap {
                        is_self_name = true;
                        break;
                    }
                }
            }
            if is_self_name {
                break;
            }
        }
        if is_self_name {
            found.push(PronounRegister::SelfName);
        }
    }

    if found.is_empty() {
        found.push(PronounRegister::Neutral);
    }
    found
}

pub fn primary_register(lines: &[&str]) -> PronounRegister {
    classify_vi_registers(lines)[0]
}

pub fn detect_ja_pronoun_cues(ja_lines: &[&str]) -> Vec<&'static str> {
    const CUES: &[&str] = &[
        "私", "あたし", "僕", "俺", "わし", "うち", "おいら", "拙者", "自分",
        "あなた", "あんた", "君", "お前", "てめえ", "貴様", "おぬし",
        "先輩", "先生", "お姉ちゃん", "お姉様", "お兄ちゃん", "お兄様", "兄ちゃん", "兄貴",
        "お義兄さん", "お義姉さん",
        "お母さん", "お父さん", "母さん", "父さん", "おじいちゃん", "おじさん", "おばあちゃん", "おばさん",
        "陛下", "殿下", "お嬢様", "旦那様", "若様", "師匠", "隊長", "様",
        "あいつ", "こいつ", "そいつ", "そっち", "こっち",
    ];
    let mut hits = Vec::new();
    for &cue in CUES {
        if ja_lines.iter().any(|l| l.contains(cue)) {
            hits.push(cue);
        }
    }
    hits
}

pub fn format_ja_pronoun_cues(ja_lines: &[&str]) -> Option<String> {
    const CUE_HINTS: &[(&[&str], &str)] = &[
        (&["お姉ちゃん", "姉さん", "姉貴", "お姉様"], "Gọi \"chị – em\" với người chị (お姉ちゃん/姉さん)"),
        (&["お兄ちゃん", "兄さん", "兄ちゃん", "兄貴", "お兄様"], "Gọi \"anh – em\" với người anh (お兄ちゃん/兄さん)"),
        (&["お義兄さん", "お義姉さん"], "Anh/chị dâu rể (お義兄さん/お義姉さん): xưng \"em – anh rể / chị dâu\""),
        (&["先輩"], "Đàn anh/đàn chị (先輩): gọi tự nhiên \"anh / chị\" (xưng \"em\"), KHÔNG dịch cứng \"Tiền bối\""),
        (&["師匠"], "Sư phụ (師匠): PHẢI gọi \"sư phụ\", đệ tử xưng \"con / trò – sư phụ\", KHÔNG đổi thành \"thầy\""),
        (&["先生"], "Thầy/cô giáo (先生): xưng \"em / trò / con – thầy / cô\""),
        (&["お母さん", "母さん", "ママ", "お父さん", "父さん", "パパ"], "Gia đình: xưng \"con – mẹ / bố\", tránh \"tôi\""),
        (&["おじいちゃん", "おばあちゃん"], "Ông bà: xưng \"cháu – ông / bà\", KHÔNG dùng \"tôi\""),
        (&["おじさん", "おばさん"], "Cô/dì/chú/bác (おじさん/おばさん): gọi \"dì / cô / chú / bác\", tự xưng \"cháu\", KHÔNG dùng \"tôi\""),
        (&["陛下"], "Hoàng đế/Quốc vương (陛下): PHẢI gọi \"bệ hạ\", bề tôi tự xưng \"thần\", đáp lệnh \"Tuân chỉ!\""),
        (&["殿下"], "Hoàng tử/Công chúa (殿下): PHẢI gọi \"điện hạ\", tự xưng \"thần\""),
        (&["お嬢様", "若様", "旦那様"], "Chủ – tớ/quý tộc (お嬢様/若様/旦那様): \"tiểu thư / thiếu gia / lão gia – tôi / thần\""),
        (&["姫様", "様"], "Tôn kính/quý tộc (様): \"thần / tôi – công chúa / ngài\""),
        (&["お前", "てめえ", "貴様"], "Sắc thái suồng sã/gay gắt (お前/てめえ/貴様): dùng \"tao – mày\" hoặc \"ta – ngươi\", tránh \"bạn\""),
        (&["あいつ", "こいつ", "そいつ"], "Ngôi 3 thân mật/suồng sã (あいつ/こいつ): dịch theo vai vế người nói (\"cậu ấy / hắn / thằng đó / nhỏ đó\"), tránh dịch cứng \"anh ta / cô ta\""),
        (&["俺"], "Ngôi 1 nam thân mật/suồng sã (俺): \"tớ\", \"tao\", \"anh\" hoặc \"tôi\" tùy quan hệ"),
        (&["僕"], "Ngôi 1 nam nhẹ nhàng/lịch sự (僕): \"tớ\", \"mình\", \"em\" hoặc \"tôi\""),
        (&["わし", "拙者", "余", "朕"], "Ngôi 1 cổ phong/trưởng bối (わし/拙者/朕): \"ta\", \"lão phu\", \"tại hạ\", \"trẫm\""),
        (&["そっち", "こっち"], "Từ chỉ hướng そっち/こっち: đổi thành ngôi nhân vật (\"cậu / em / anh / tớ\"), KHÔNG dịch cứng \"bên đó / bên này\""),
    ];
    let mut hints = Vec::new();
    for &(needles, desc) in CUE_HINTS {
        if needles.iter().any(|n| ja_lines.iter().any(|line| line.contains(n))) {
            hints.push(format!("- {desc}"));
            if hints.len() >= 8 {
                break;
            }
        }
    }
    if hints.is_empty() {
        None
    } else {
        Some(format!("[Japanese Pronoun & Address Cues]\n{}", hints.join("\n")))
    }
}

fn rank_established_registers(prev_vi_pages: &[&[String]]) -> HashMap<PronounRegister, usize> {
    let start = prev_vi_pages.len().saturating_sub(6);
    let recent = &prev_vi_pages[start..];
    let mut counts: HashMap<PronounRegister, usize> = HashMap::new();
    for (idx, page) in recent.iter().enumerate() {
        let weight = if idx + 2 >= recent.len() { 2 } else { 1 };
        let refs: Vec<&str> = page.iter().map(String::as_str).collect();
        for reg in classify_vi_registers(&refs) {
            if reg.is_strong_lockable() {
                *counts.entry(reg).or_insert(0) += weight;
            }
        }
    }
    counts
}

pub fn summarize_pronoun_lock(prev_vi_pages: &[&[String]]) -> Option<String> {
    let counts = rank_established_registers(prev_vi_pages);
    let (&best, _) = counts
        .iter()
        .max_by_key(|(reg, cnt)| (**cnt, usize::from(**reg != PronounRegister::ToiAnhChi)))?;
    Some(format!(
        "[Active Pronoun Lock] Keep established Vietnamese register from earlier pages: {}",
        best.label()
    ))
}

fn is_specialized_register(reg: PronounRegister) -> bool {
    matches!(
        reg,
        PronounRegister::ChiEm
            | PronounRegister::AnhEm
            | PronounRegister::ConChaMe
            | PronounRegister::ChauOngBa
            | PronounRegister::ChauChuBacCo
            | PronounRegister::ThayCoTro
            | PronounRegister::TaiHaCacHa
            | PronounRegister::TaNguoi
            | PronounRegister::ToCau
            | PronounRegister::TaoMay
            | PronounRegister::ThanBeHa
    )
}

fn contains_robotic_ban(vi_line: &str) -> bool {
    let words = tokenize_vi_words(vi_line);
    for (idx, tok) in words.iter().enumerate() {
        if tok == "bạn" {
            let compound_after = words.get(idx + 1).is_some_and(|w| {
                matches!(w.as_str(), "bè" | "học" | "thân" | "cùng")
            });
            let compound_before = idx > 0
                && matches!(words[idx - 1].as_str(), "kết" | "người");
            if !compound_after && !compound_before {
                return true;
            }
        }
    }
    false
}

pub fn check_pronoun_drift(
    prev_vi_pages: &[&[String]],
    current_vi: &[String],
    current_ja: &[String],
) -> Option<String> {
    if prev_vi_pages.is_empty() {
        return None;
    }
    let prev_counts = rank_established_registers(prev_vi_pages);
    let (&dominant, &dom_count) = prev_counts
        .iter()
        .max_by_key(|(reg, cnt)| (**cnt, usize::from(**reg != PronounRegister::ToiAnhChi)))?;

    let curr_refs: Vec<&str> = current_vi.iter().map(String::as_str).collect();
    let curr_regs = classify_vi_registers(&curr_refs);
    let specialized_established = is_specialized_register(dominant);

    // 1. Detect literal "bên đó"/"bên này" for そっち/こっち when specialized register is established.
    if specialized_established
        && current_ja.iter().any(|j| j.contains("そっち") || j.contains("こっち"))
        && current_vi.iter().any(|v| {
            let l = v.to_lowercase();
            l.contains("bên đó") || l.contains("bên này")
        })
        && !curr_regs.contains(&dominant)
    {
        return Some(format!(
            "pronoun_drift: literal 'bên đó/bên này' instead of established `{}`",
            dominant.label()
        ));
    }

    // 2. Detect robotic standalone "bạn" when an intimate/kinship/rough/royal/role register is established.
    if specialized_established
        && current_vi.iter().any(|v| contains_robotic_ban(v))
        && !curr_regs.contains(&dominant)
    {
        return Some(format!(
            "pronoun_drift: robotic 'bạn' instead of established `{}`",
            dominant.label()
        ));
    }

    // 3. Detect abrupt shift from established register to stiff "bạn" or "tôi" without polite/cold cue.
    let has_polite_shift_cue = current_ja
        .iter()
        .any(|j| j.contains("です") || j.contains("ます") || j.contains("あなた") || j.contains("君には") || j.contains("結構です") || j.contains("もういい") || j.contains("他人行儀"));
    let uses_standalone_toi = current_vi
        .iter()
        .any(|v| tokenize_vi_words(v).iter().any(|w| w == "tôi"));
    if dom_count >= 1
        && matches!(
            dominant,
            PronounRegister::ChiEm
                | PronounRegister::AnhEm
                | PronounRegister::ConChaMe
                | PronounRegister::ChauOngBa
                | PronounRegister::ChauChuBacCo
                | PronounRegister::ThayCoTro
                | PronounRegister::TaiHaCacHa
                | PronounRegister::ThanBeHa
                | PronounRegister::TaoMay
        )
        && !has_polite_shift_cue
        && !curr_regs.contains(&dominant)
        && (curr_regs.contains(&PronounRegister::ToiAnhChi) || uses_standalone_toi)
    {
        return Some(format!(
            "pronoun_drift: shifted from `{}` to distant `tôi – bạn/anh/chị`",
            dominant.label()
        ));
    }

    None
}
