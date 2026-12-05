// Cấu hình JVR v2 dịch Nhật -> Việt trực tiếp trên trình duyệt Lilyzono (`wllama`)
// (`web/frontend/translation/browser-llm.ts`, `index-page.ts`, `jvr-manga.ts`).

export const JVR_BROWSER_ENTRY = {
  jvr: {
    label: 'JVR',
    minBytes: 2.7e9,
    nCtx: 6144,
    url: 'https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf',
  },
} as const;

export const JVR_ANTI_REPETITION_SAMPLING = {
  temperature: 0.25,
  top_p: 0.85,
  top_k: 40,
  min_p: 0.05,
  penalty_repeat: 1.15,
  penalty_last_n: 96,
  penalty_freq: 0.15,
  penalty_present: 0.10,
} as const;

// Gợi ý khóa xưng hô cho trình duyệt (khớp `pronouns::summarize_pronoun_lock` trong `src/pronouns.rs`)
// để không bị trôi vai vế hoặc dịch cứng "bên đó"/"bên này" cho そっち/こっち.
export function formatPronounLockHint(establishedPair: string | null): string {
  return establishedPair
    ? `[Active Pronoun Lock] Keep established Vietnamese register from earlier pages: ${establishedPair}`
    : '';
}
