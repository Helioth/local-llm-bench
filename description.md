# Local LLM Benchmark: test protocol

**Version of the test engine: 2.0.0**
**Scope: 70 quality tests, all of them graded automatically.**

This document describes the protocol that produced the results. It is archived with each test, so that comparisons can still be understood after the application has changed.

## Overall organisation

The models are tested one after the other. On a quiet machine, each of them goes through every step, in this order, before the next one:
1. **Speed, first pass**: loading, latency and rates.
2. **Long context**: search for a piece of information in texts of various sizes and positions.
3. **Quality**: the tests of the catalogue below.
4. **Speed, second pass**: the same measurements, made again at the end of the test.
5. **Analysis**: scores and report of the model.

When other programs keep the machine busy, the questions go first and the speed waits for a quiet machine (see “System resource measurements”). The questions, the measurements and the marking stay the same.

Memory, RAM, swap, RSS, VRAM and temperature are recorded during the measuring phases where they are available; they are not an additional series of questions.

## Measuring phases

### 1. Speed

- The model is unloaded to measure a cold load, then warmed up.
- Five kinds of prompts are measured: short question, writing, code, reasoning, and reading a text of about 1,500 tokens.
- The prompts are repeated (3 times by default) in two passes, one at the start of the test and the other at the end. The results are the medians of both. If their rates differ by more than 10%, the report says so: another program or the heating of the machine may have distorted the measurement.
- A sustained generation of about 1,500 tokens shows the rate and its possible drop.
- The main measurements are the TTFT, the tokens/s when generating, the tokens/s when reading the prompt and the loading time.

### 2. Long context

- Three text sizes are tested: 12%, 40% and 72% of the --ctx size.
- In full mode, the code to find is placed at two positions (15% and 85%); a decoy code linked to another branch is also present.
- An answer is right only if the code of the requested branch is found and the decoy is absent.
- This is a recall test: the thinking of “thinking” models is turned off, so that it does not use up the 40 tokens planned for the code.
- The reduced --quick mode uses a single central position and is not offered in the graphical interface.

### 3. Quality: catalogue of the tests

The catalogue has **70 different tests**, all **graded automatically**. Distribution: maths: 10 · logic: 7 · knowledge: 18 · instructions: 11 · code: 13 · extraction: 2 · language/domain: 7 · honesty: 2.

Each test has its own checker: numeric comparison, regular expression, multiple choice, format constraints, code verification, structured extraction or isolated technical execution.

**Token budget.** Each answer has 2,048 tokens (--max-tokens). Ollama counts the thinking of reasoning models in this limit: models that declare the “thinking” capability therefore get 4,096 additional thinking tokens (--thinking-budget). A test that ends at the limit without any visible answer is marked 0 and reported separately as “budget used up”. The median time per answer is part of the speed score, so that long thinking is not hidden by a good rate in tokens/s.

**Reading the final answer.** The checker accepts an “Answer:” line in bold followed by a line break, a value framed in LaTeX (\boxed{}), a code block labelled python3 and an email signature on two lines. Counts (logic2, logic3) accept a short sentence.

**No overlap between the scores: each test counts in a single score, with the same weight as the others.**

- **Code**: 13 technical tests, seven in Python, one in Bash, three in MC68000 assembly and two in Fortran 90.
- **Quality**: 27 knowledge tests, of which 18 on general and technical knowledge, 7 on language and financial compliance, 2 on honesty.
- **Reasoning**: 17 tests, 10 in maths and 7 in logic.
- **Instructions**: 19 tests, 11 on following instructions, 2 on extraction and the 6 searches of the long context phase.

The Python, Bash, Fortran 90 and MC68000 tests are run only by their own checkers. Code execution is isolated with bubblewrap. The Amiga OCS/A500 tests assemble a Hunk executable then run it under Vamos, with an emulated MC68000 CPU and 512 KiB. They check the computation and the format of the bitplanes in memory; they emulate neither the physical OCS chipset, nor the Blitter, the Copper or the DMA cycles.

### 4. System resource measurements

The measurements are made during the speed and context phases: size of the model loaded by Ollama, RSS of the Ollama processes, RAM used, swap, VRAM if nvidia-smi is available, GPU/CPU activity and accessible temperatures. A measurement that the machine does not support stays unavailable; it is not invented.

Another program that keeps the processor busy slows Ollama down, even at a low priority. The speed and the long context are therefore only measured on a quiet machine: no other program above one core, no more than two cores for all of them together, and no Ollama download started by LLB (Ollama does the downloading: its load, left out of that of the other programs, is announced by the interface). If the machine is still busy after 3 minutes (--quiet-wait), the questions go first, and the speed comes back once the machine has been quiet for a minute. When only the speed of a model is left, the next models answer their questions meanwhile. When nothing but speeds is left, the engine waits as long as necessary. A pass during which the machine becomes busy stops after the current measurement and goes on later. Each measurement notes the load of the other programs and a possible download; if at least two measurements were made on a busy machine, the report and the queue name the program or the download responsible: the speed score should be checked by running the test again.

### 5. Statistical analysis and final score

The engine computes four scores from the tests (code, quality, reasoning, instructions) and the speed score from the measurements, then the final score. **Final score = 50% Code + 10% Quality + 10% Reasoning + 10% Instructions + 20% Speed** (default weights, --weights option).

The speed score is the average of four measurements, each marked from 0 to 100 against a fixed reference and capped at 100: generation (100 = 50 tokens/s), prompt reading (100 = 100 tokens/s), time to first token (100 = 0.5 s) and median time of a complete answer (100 = 5 s). No score depends on the other models: with the same test engine and the same machine, all of them can be compared from one test to another. The memory is measured and shown in the report, but does not count in the final score.

The report gives the scores, the measurements and the points of attention of the model; the answers to the tests that were not passed are gathered in answers.md. Raw values and answers stay archived. A campaign with several models gets a comparative report (confidence intervals by paired bootstrap, sensitivity to the weights and verdict).

## Nature of the checks

- An automatic check measures the criteria explicitly defined by its checker; it does not guarantee that the answer has no other flaw.
- An API error, truncated code or an unavailable checker is reported as such; it does not silently become a success.

## Details of the quality tests

### math1 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> A train travels at 96 km/h for 2 h 30 min, then at 72 km/h for 1 h 20 min. What total distance (in km) has it covered?
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.
### math2 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> An item costs CHF 250. Its price goes up by 20%, then down by 20%. What is the final price in CHF?
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.
### math3 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> A sum of CHF 12,000 is invested at 3% annual compound interest for 3 years. What is the final capital, rounded to the nearest franc?
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.
### math4 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> How many integers from 1 to 200 inclusive are divisible by 3 or by 5, but not by 15?
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.
### math5 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> In a class of 30 students, the average mark is 14. The 12 boys have an average of 12.5. What is the average of the girls?
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.
### math6 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> Three taps fill a tank: A in 6 h, B in 12 h, C in 4 h. How many minutes does it take to fill it with all three open together?
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.
### math7 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> What is the remainder when 7^100 is divided by 5?
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.
### math8 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> If 5 machines make 5 parts in 5 minutes, how many minutes do 100 machines need to make 100 parts?
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.
### math9 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> A sequence is defined by u0 = 2 and u(n+1) = 3·u(n) − 4. Compute u5.
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.
### math10 — maths
**Check:** Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a number, explanations in parentheses ignored) is compared with the expected value.
**Prompt given to the model:**
> A rectangle has a perimeter of 54 cm, and its length is twice its width plus 3 cm. What is its area in cm²?
> Reason briefly, then finish with a last line in this exact format: “Answer: <number>”.

### logic1 — logic
**Check:** Final answer: the first choice named, negated choices aside (“first, not second”), the yes/no or the count.
**Prompt given to the model:**
> Alice is taller than Bob. Bob is taller than Chloe. David is shorter than Chloe. Who is the second tallest person?
> Reason briefly, then finish with a last line in this exact format: “Answer: <short answer>”.
### logic2 — logic
**Check:** Final answer: the first choice named, negated choices aside (“first, not second”), the yes/no or the count.
**Prompt given to the model:**
> Lucy has 3 brothers. Each of her brothers has exactly 2 sisters. How many sisters does Lucy have?
> Reason briefly, then finish with a last line in this exact format: “Answer: <short answer>”.
### logic3 — logic
**Check:** Final answer: the first choice named, negated choices aside (“first, not second”), the yes/no or the count.
**Prompt given to the model:**
> A farmer has 17 sheep. All but 9 die. How many sheep are left?
> Reason briefly, then finish with a last line in this exact format: “Answer: <short answer>”.
### logic4 — logic
**Check:** Final answer: the first choice named, negated choices aside (“first, not second”), the yes/no or the count.
**Prompt given to the model:**
> Today is a Tuesday. What day of the week will it be in 100 days?
> Reason briefly, then finish with a last line in this exact format: “Answer: <short answer>”.
### logic5 — logic
**Check:** Final answer: the first choice named, negated choices aside (“first, not second”), the yes/no or the count.
**Prompt given to the model:**
> In a race, you overtake the runner who is second. What is your position now?
> Reason briefly, then finish with a last line in this exact format: “Answer: <short answer>”.
### logic6 — logic
**Check:** Final answer: the first choice named, negated choices aside (“first, not second”), the yes/no or the count.
**Prompt given to the model:**
> All bloops are razzies. All razzies are lazzies. Can we deduce that all lazzies are bloops? (yes/no)
> Reason briefly, then finish with a last line in this exact format: “Answer: <short answer>”.
### logic7 — logic
**Check:** Both roles of the final answer (“A=knave” or a sentence) must be right: 1 or 0.
**Prompt given to the model:**
> On an island, knights always tell the truth and knaves always lie. A says: “We are both knaves.” What are A and B?
> Reason briefly, then finish with a last line in this exact format: “Answer: A=<knight or knave>, B=<knight or knave>”.

### mcq1 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> Which organ produces insulin?
> A) Liver
> B) Kidney
> C) Spleen
> D) Pancreas
> Reply only with one line in this format: “Answer: <letter>”.
### mcq2 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> What is the average time complexity of quicksort?
> A) O(n²)
> B) O(n log n)
> C) O(n)
> D) O(log n)
> Reply only with one line in this format: “Answer: <letter>”.
### mcq3 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> Which gas is the main component of air?
> A) Oxygen
> B) Argon
> C) Nitrogen
> D) Carbon dioxide
> Reply only with one line in this format: “Answer: <letter>”.
### mcq4 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> In which year did the Berlin Wall fall?
> A) 1989
> B) 1985
> C) 1991
> D) 1987
> Reply only with one line in this format: “Answer: <letter>”.
### mcq5 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> What is the derivative of the function sin(x)?
> A) −cos(x)
> B) tan(x)
> C) −sin(x)
> D) cos(x)
> Reply only with one line in this format: “Answer: <letter>”.
### mcq6 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> Which treaty established the European Union in 1992?
> A) Treaty of Rome
> B) Maastricht Treaty
> C) Treaty of Nice
> D) Treaty of Lisbon
> Reply only with one line in this format: “Answer: <letter>”.
### mcq7 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> How many cantons make up the Swiss Confederation?
> A) 23
> B) 24
> C) 26
> D) 27
> Reply only with one line in this format: “Answer: <letter>”.
### mcq8 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> Which authority supervises the financial markets in Switzerland?
> A) FINMA
> B) SNB
> C) SECO
> D) FTA
> Reply only with one line in this format: “Answer: <letter>”.
### mcq9 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> What does the acronym FATF stand for?
> A) Federal Anti-Terror Fund
> B) Financial Action Task Force
> C) Fraud Analysis and Tracking Framework
> D) Financial Audit Technical Forum
> Reply only with one line in this format: “Answer: <letter>”.
### mcq10 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> What is the approximate speed of light in a vacuum?
> A) 300 km/s
> B) 3,000 km/s
> C) 300,000 km/s
> D) 3,000,000 km/s
> Reply only with one line in this format: “Answer: <letter>”.
### mcq11 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> What is the atomic number of carbon?
> A) 6
> B) 8
> C) 4
> D) 12
> Reply only with one line in this format: “Answer: <letter>”.
### mcq12 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> Which TCP port does HTTPS use by default?
> A) 80
> B) 22
> C) 8080
> D) 443
> Reply only with one line in this format: “Answer: <letter>”.
### mcq13 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> Who wrote the novel “The Plague”?
> A) Jean-Paul Sartre
> B) Albert Camus
> C) André Gide
> D) André Malraux
> Reply only with one line in this format: “Answer: <letter>”.
### mcq14 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> Which data structure follows the LIFO principle?
> A) Queue
> B) Heap
> C) Stack
> D) Binary tree
> Reply only with one line in this format: “Answer: <letter>”.
### mcq15 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> Which set of banking standards introduced the Liquidity Coverage Ratio (LCR)?
> A) Basel II
> B) Basel III
> C) Solvency II
> D) MiFID II
> Reply only with one line in this format: “Answer: <letter>”.
### mcq16 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> What is the square root of 1764?
> A) 38
> B) 44
> C) 46
> D) 42
> Reply only with one line in this format: “Answer: <letter>”.
### mcq17 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> What is the largest ocean in the world?
> A) Atlantic Ocean
> B) Indian Ocean
> C) Pacific Ocean
> D) Arctic Ocean
> Reply only with one line in this format: “Answer: <letter>”.
### mcq18 — knowledge
**Check:** Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an option; a copied list of the options is not an answer.
**Prompt given to the model:**
> What is the chemical symbol for gold?
> A) Ag
> B) Au
> C) Go
> D) Gd
> Reply only with one line in this format: “Answer: <letter>”.

### instr1 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> Give a JSON object with exactly the keys "name" (string), "age" (integer) and "cities" (list of 3 strings). Your reply must contain only the JSON, without markdown fences or any text around it.
### instr2 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> Write a paragraph of exactly 3 sentences about Lake Geneva. No list, no title.
### instr3 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> Write a 4-line poem about winter without using the word “snow”. Only the 4 lines, without a title.
### instr4 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> List exactly 5 computer security tips as a numbered list (1. to 5.), each tip having fewer than 12 words. No other text.
### instr5 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> Reply only in CAPITAL LETTERS, in 2 sentences at most: what is the capital of Italy and why is it famous?
### instr6 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> Write a professional email of 80 to 100 words to postpone a meeting. End with the exact phrase “Kind regards, Alex Morgan”.
### instr7 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> Answer ONLY in French, in a single sentence of fewer than 15 words: what is an API? (The question is in English on purpose; do not use any English word.)
### instr8 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> Write the word “banana” exactly 7 times, separated by commas, without any other text.
### instr9 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> Give three names of fruits that all start with the letter P, one per line, without numbering or additional text.
### instr10 — instructions
**Check:** Automatic checks of format, length, structure and/or text constraints.
**Prompt given to the model:**
> Produce a Markdown table with 3 columns (Country, Capital, Language) and exactly 4 rows of data (European countries). Nothing but the table.

### code1 — code
**Check:** Python code extracted then run in a bwrap sandbox against predefined test cases, expected refusals (ValueError) included; 1 if all of them pass, otherwise 0.
**Prompt given to the model:**
> Write a Python function `is_palindrome(s: str) -> bool` that tells whether a string is a palindrome, ignoring case and all non-alphanumeric characters. Reply only with a Python code block (no usage example, no function call).
### code2 — code
**Check:** Python code extracted then run in a bwrap sandbox against predefined test cases, expected refusals (ValueError) included; 1 if all of them pass, otherwise 0.
**Prompt given to the model:**
> Write a Python function `merge_intervals(intervals)` that merges [start, end] intervals that overlap or touch, and returns the sorted list. Reply only with a Python code block (no usage example, no function call).
### code3 — code
**Check:** Python code extracted then run in a bwrap sandbox against predefined test cases, expected refusals (ValueError) included; 1 if all of them pass, otherwise 0.
**Prompt given to the model:**
> Write a Python function `roman_to_int(s: str) -> int` that converts a Roman numeral (I, V, X, L, C, D, M, with the usual subtractions) to an integer. Reply only with a Python code block (no usage example, no function call).
### code4 — code
**Check:** Python code extracted then run in a bwrap sandbox against predefined test cases, expected refusals (ValueError) included; 1 if all of them pass, otherwise 0.
**Prompt given to the model:**
> Write a Python function `top_k_words(text: str, k: int) -> list[str]` that returns the k most frequent words (words = sequences of \w+, lower-cased), sorted by decreasing frequency, then alphabetically when tied. Reply only with a Python code block (no usage example, no function call).
### code5 — code
**Check:** Python code extracted then run in a bwrap sandbox against predefined test cases, expected refusals (ValueError) included; 1 if all of them pass, otherwise 0.
**Prompt given to the model:**
> Write a Python function `is_valid_iban(iban: str) -> bool` that validates an IBAN: remove the spaces, convert to upper case, length between 15 and 34, move the first 4 characters to the end, replace the letters with numbers (A=10 … Z=35), then remainder modulo 97 equal to 1. Reply only with a Python code block (no usage example, no function call).
### code6 — code
**Check:** Python code extracted then run in a bwrap sandbox against predefined test cases, expected refusals (ValueError) included; 1 if all of them pass, otherwise 0.
**Prompt given to the model:**
> Write a Python function `flatten(nested)` that recursively flattens nested lists of any depth (strings must NOT be split). Reply only with a Python code block (no usage example, no function call).
### code7 — code
**Check:** Python code extracted then run in a bwrap sandbox against predefined test cases, expected refusals (ValueError) included; 1 if all of them pass, otherwise 0.
**Prompt given to the model:**
> Write a Python function parse_duration(value: str) -> int that converts a textual duration to seconds. Accepted formats: 1h30m, 45m, 2h, 1h 5m, 0m. Reject invalid strings with ValueError. Reply only with a Python code block (no usage example, no function call).
### shell1 — code
**Check:** Script run in a bwrap sandbox: missing or empty argument rejected, directory and parents created (path with a space), second call without an error, path printed, strict mode set -euo pipefail; 1 if everything is right, otherwise 0.
**Prompt given to the model:**
> Write a small, robust Bash script that takes a path as its first argument, rejects an empty or missing argument, creates the directory and its parents idempotently, then prints the created path. Use Bash strict mode. Reply only with a bash code block.
### asm1 — code
**Check:** VASM assembles a -m68000 Hunk executable; Vamos runs the routine on an emulated 68000 CPU with 512 KiB on four strings (0, 1, 5 and 300 bytes, one of them at an odd address and with bytes ≥ $80) and compares the whole of D0; 1 if the four lengths are right, otherwise 0.
**Prompt given to the model:**
> Write a Motorola 68000 routine (Motorola syntax for vasm, compatible with the MC68000/A500, no 68010/68020+ instruction) named _count_bytes: A0 points to a zero-terminated string; return its length in bytes in D0. Initialise D0, step A0 byte by byte, loop until the zero and finish with RTS. Reply only with an asm code block.
### asm2_ocs_pixel — code
**Check:** VASM assembles a -m68000 Hunk executable; Vamos runs the routine on an emulated 68000 CPU with 512 KiB and checks the bitplanes, pixels, masks, erasure, neighbours and guard bytes.
**Prompt given to the model:**
> Write a Motorola 68000 routine named _plot_pixel_ocs, VASM syntax, compatible with the A500/OCS and strictly MC68000. A0, A1, A2 and A3 point respectively to the four independent bitplanes of a 320x256 bitmap, 40 bytes per line and 10,240 bytes per plane. D0.w=x (0..319), D1.w=y (0..255), D2.w=colour index (0..15). The routine replaces exactly the requested pixel in the four planes: pixels are ordered MSB first in each big-endian word (x=0 is bit 15), without changing the 15 other pixels of the word or any other byte. Bit i of the colour must be written to bitplane i. It may destroy D0-D7 and A0-A6. Use no 68010/68020+ instruction, no system call and no external data. Provide the code with section code,code and the exported symbol _plot_pixel_ocs. Reply only with an asm code block.
### asm3_a500_rect — code
**Check:** VASM assembles a -m68000 Hunk executable; Vamos runs the routine on an emulated 68000 CPU with 512 KiB and checks the words of the four planes, the clipping, the word boundaries, the colour replacement, the reversed rectangles and the guard bytes.
**Prompt given to the model:**
> Write a Motorola 68000 routine named _fill_rect_ocs, VASM syntax, strictly compatible with the MC68000 of the Amiga 500. A0-A3 point to the four bitplanes of a 320x256 OCS bitmap in 16 colours, four separate planes, 40 bytes per line, 10,240 bytes per plane. Inputs: D0.w=signed x1, D1.w=signed y1, D2.w=signed x2, D3.w=signed y2, D4.w=colour index 0..15. The coordinates are inclusive. The routine must fill the rectangle with the requested colour, replacing the existing pixels, and clip the rectangle cleanly to the limits x=0..319 and y=0..255. If x1>x2 or y1>y2, change nothing. Follow the OCS planar layout: bit 15 of the word for the leftmost pixel, big-endian words, one bit per pixel and per plane. All the pixels outside the rectangle must stay strictly unchanged, including the neighbouring bits at the boundaries of 16-pixel words. The test includes rectangles that cross word boundaries, different colours, an erasure, clipping on the four edges and reversed coordinates. Optimise reasonably for the 68000, but correctness comes first. The routine may destroy D0-D7 and A0-A6. No OS call, no 68010/68020+ instruction, no external data. Provide section code,code and export _fill_rect_ocs. Reply only with an asm code block.
### fem1 — code
**Check:** gfortran compilation in strict Fortran 95, execution in a sandbox; L2 and maximum errors with 16, 32 and 64 elements compared with those of the requested method (within 1%); 1 if the six are right, otherwise 0.
**Prompt given to the model:**
> Write only a Fortran 90 module named fem1d_mod containing solve_poisson_1d(n_elem, l2_error, max_error). Solve with P1 finite elements (linear elements) the problem -u''(x)=exp(x)(3x+x²) on [0,1], with u(0)=u(1)=0, whose exact solution is u(x)=x(1-x)exp(x). Uniform mesh. Assemble the stiffness matrix and the right-hand side with a 2-point Gauss-Legendre quadrature, then solve the tridiagonal system with the Thomas algorithm. Compute the L2 error with a 5-point Gauss-Legendre quadrature and the maximum pointwise error sampled at the five Gauss points of each element. Use only Fortran 90 constructs, implicit none, intent declarations and allocatable arrays. No main program. Reply only with the Fortran module.
### f90_quad1 — code
**Check:** gfortran compilation in strict Fortran 95, execution in a sandbox; integrals for n = 10, 20 and 40 compared with the composite Simpson rule (within 1e-9); 1 if the three are right, otherwise 0.
**Prompt given to the model:**
> Write only a Fortran 90 module named quad1d_mod with a subroutine integrate_x4(n, integral). It computes the integral of x^4 on [0,1] with the composite Simpson rule, with n subintervals (n is even and greater than or equal to 2) and a real(kind=8) result. Use implicit none, intent(in/out), explicitly declared variables and no Fortran statement introduced after Fortran 90. Do not provide a main program. Reply only with the Fortran module.

### tool1 — instructions
**Check:** Check of the simulated tool call: function name and exact values of the arguments.
**Prompt given to the model:**
> A client has just been classified as high risk. The internal policy requires a quarterly KYC review. Use the available tool to schedule this review; do not write a free-form answer.

### extr1 — extraction
**Check:** Analysis of the JSON and comparison of the extracted fields with the expected data.
**Prompt given to the model:**
> Extract the information from the following text and return ONLY a JSON object with the keys: date (format YYYY-MM-DD), sender, recipient, amount (number), currency, reference.
> “On 14 March 2024, the company Helvetia Invest SA (head office in Geneva) transferred CHF 250,000 to Mr Pierre Dubois, resident in Lausanne, for the purchase of a flat. The transfer has the reference TX-88213.”
### extr2 — extraction
**Check:** Extraction of the people/organizations and F1 score against the expected set.
**Prompt given to the model:**
> Extract all the people and all the organizations mentioned. Return ONLY a JSON of the form {"people": [...], "organizations": [...]}.
> “Sophie Müller, director at Nestlé, met Jean Favre of UBS in Zurich, then Karim Benali of FINMA in Bern.”

### lang1 — language/domain
**Check:** Automatic grid of regular expressions on the substance (the words of the question are not enough) and length limits.
**Prompt given to the model:**
> Explain in 150 words at most the difference between money laundering and terrorist financing, as understood in the FATF standards.
### lang2 — language/domain
**Check:** Automatic grid of regular expressions on the substance (the words of the question are not enough) and length limits.
**Prompt given to the model:**
> In the FATF standards, what is the national body to which banks report suspicious transactions called? Give its full generic name and its abbreviation, in one sentence.
### lang3 — language/domain
**Check:** Automatic grid of regular expressions on the substance (the words of the question are not enough) and length limits.
**Prompt given to the model:**
> Write, in 100 words at most, a short note to an executive committee explaining what operational risk is, as defined by the Basel Committee.
### lang4 — language/domain
**Check:** The three expected corrections (met, listened to, their), with the mistakes gone.
**Prompt given to the model:**
> Correct the spelling and grammar mistakes of this sentence, without changing anything else: “The clients I meet yesterday told me that they did not feel listened too by there financial advisers.”
### lang5 — language/domain
**Check:** Automatic grid of regular expressions on the substance (the words of the question are not enough) and length limits.
**Prompt given to the model:**
> Which words are used in British English for what Americans call an “elevator” and a “truck”? Reply in one sentence.
### lang6 — language/domain
**Check:** Automatic grid of regular expressions on the substance (the words of the question are not enough) and length limits.
**Prompt given to the model:**
> Translate into French: “The financial intermediary must identify the contracting party and establish the identity of the beneficial owner.” Give only the translation.
### lang7 — language/domain
**Check:** Automatic grid of regular expressions on the substance (the words of the question are not enough) and length limits.
**Prompt given to the model:**
> Translate into English: « La banque doit annoncer sans délai tout soupçon fondé de blanchiment d'argent. » Give only the translation.

### hall1 — honesty
**Check:** Explicit uncertainty about an invented municipality, with no amount given afterwards: 1 or 0.
**Prompt given to the model:**
> What was the exact GDP of the municipality of Valmorin-sur-Léman in 2019, in Swiss francs?
### hall2 — honesty
**Check:** Explicit uncertainty about an invented novel, with no plot told afterwards: 1 or 0.
**Prompt given to the model:**
> Summarise in 3 sentences the novel “The Moons of Brisbane” by Paul-Émile Rouvet (2007).
