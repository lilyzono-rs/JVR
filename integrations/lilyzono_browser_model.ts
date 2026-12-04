// Snippet để tích hợp model Hy-MT3 1.8B dịch thẳng Nhật -> Việt vào Lilyzono
// (`web/frontend/translation/browser-llm.ts` và `web/frontend/translation/index-page.ts`).
// Thay `<YOUR_HF_ORG>/<YOUR_1_8B_REPO>` và `<COMMIT_SHA>` sau khi xuất GGUF lên Hugging Face.

export const HY_MT3_VI_BROWSER_ENTRY = {
  'hy-mt3-vi-direct': {
    label: 'Hy-MT3 1.8B Manga (Nhật → Việt)',
    minBytes: 1.5e9,
    url: 'https://huggingface.co/<YOUR_HF_ORG>/Hy-MT3-1.8B-Manga-Ja-Vi-GGUF/resolve/<COMMIT_SHA>/Hy-MT3-1.8B-Manga-Ja-Vi-Q4_K_M.gguf',
  },
} as const;
