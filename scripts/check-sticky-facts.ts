import assert from "node:assert/strict";
import { hasBareStickyFactAnswers, hasForbiddenStickyFactKeys, normalizeStickyFacts } from "../server/sticky-facts";

const normalized = normalizeStickyFacts({
  answered_questions: "legacy aggregate",
  q1_answer: "A",
  project_brief: "Build a SaaS",
  answer_1: "B",
  question_2: "What is the target audience?",
  answer_2: "B2C",
  question_1: "What are you building?",
  requirements: "Keep it simple"
});

assert.deepEqual(Object.keys(normalized), [
  "project_brief",
  "requirements",
  "question_1",
  "answer_1",
  "question_2",
  "answer_2"
]);
assert.equal(normalized.answer_1, "B");
assert.equal(normalized.answer_2, "B2C");
assert.equal(hasForbiddenStickyFactKeys({ answered_questions: "legacy" }), true);
assert.equal(hasForbiddenStickyFactKeys({ question_1: "Q", answer_1: "B2C" }), false);
assert.equal(hasBareStickyFactAnswers({ answer_1: "B" }), true);
assert.equal(hasBareStickyFactAnswers({ " answer_1 ": "B" }), true);
assert.equal(hasBareStickyFactAnswers({ answer_1: "B2C" }), false);
assert.equal(hasBareStickyFactAnswers({ answer_1: "Да" }), true);

console.log("sticky-facts normalization check passed");
