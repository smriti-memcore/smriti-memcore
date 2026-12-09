import type { ProviderPrompts } from "../../types/prompts"

export interface SmritiSearchResult {
  id: string
  content: string
  score: number
  pinned?: boolean
  room?: string
  createdAt?: string
  metadata?: Record<string, unknown>
}

export function formatSmritiContext(context: unknown[]): string {
  const results = context as SmritiSearchResult[]

  if (!results || results.length === 0) {
    return "No relevant memories found."
  }

  return results
    .map((result, i) => {
      const pinBadge = result.pinned ? " [PINNED INSTRUCTION]" : ""
      const roomPart = result.room ? ` | Room: ${result.room}` : ""
      return `[Memory ${i + 1}${pinBadge}${roomPart}]\n${result.content}`
    })
    .join("\n\n---\n\n")
}

export function buildSmritiAnswerPrompt(
  question: string,
  context: unknown[],
  questionDate?: string
): string {
  const retrievedContext = formatSmritiContext(context)

  return `You are a question-answering assistant powered by SMRITI, a neuro-inspired long-term memory system.
Answer the question based ONLY on the retrieved memory context below.

Question: ${question}
Question Date: ${questionDate || "Not specified"}

Retrieved Memories (chronologically & semantically ranked):
${retrievedContext}

Instructions:
- Carefully check [Turn X], Session IDs, and Date headers to resolve temporal ordering and knowledge updates.
- Follow any [PINNED INSTRUCTION] memories strictly.
- When facts have been updated across turns/sessions, use the most recent information.
- If the retrieved context does not contain enough information to answer, respond with "I don't know".
- Base your answer ONLY on the retrieved memories above.

Reasoning:
[Brief step-by-step synthesis of the relevant memories and dates]

Answer:
[Your clear, concise final answer]`
}

export const SMRITI_PROMPTS: ProviderPrompts = {
  formatContext: formatSmritiContext,
  answerPrompt: buildSmritiAnswerPrompt,
}

export default SMRITI_PROMPTS
