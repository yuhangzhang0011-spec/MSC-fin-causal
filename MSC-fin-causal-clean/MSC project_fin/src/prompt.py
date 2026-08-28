from typing import Optional
import os


def build_prompt(text: str, question: str, answer: Optional[str] = None) -> str:
    style = os.environ.get("PROMPT_STYLE", "v1")
    if style == "v1":
        prompt = f"""You are a financial causality extraction system.

Instruction:
- Copy an answer as an EXACT substring from the Text.
- Output ONLY one line in the format: <ANSWER>...<\/ANSWER>
- Do not add any words not present in the Text.
- If multiple candidates exist, choose the shortest phrase that fully answers the question.
- Do not begin the answer with introductory phrases like 'As noted', 'Therefore', 'During', 'Because'.

Text:
{text}

Question:
{question}

Output:""".strip()
    else:
        prompt = f"""You are a financial causality extraction system.

Rules:
1) The answer must be an EXACT substring from the Text.
2) Wrap the answer with <ANSWER> and </ANSWER>.
3) Do NOT paraphrase or add any words.

Text:
{text}

Question:
{question}

Answer:""".strip()

    if answer is not None and str(answer).strip() != "":
        prompt += f" <ANSWER>{answer}</ANSWER>"

    return prompt


if __name__ == "__main__":
    text = "Profit dropped due to rising costs."
    question = "What is the cause?"
    answer = "rising costs"

    print(build_prompt(text, question))
    print(build_prompt(text, question, answer))