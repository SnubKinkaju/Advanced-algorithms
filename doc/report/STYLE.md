# How we write the report

The report is in English. These rules apply to every section, so that the report reads as one text.
`sections/method-brute-force.tex` follows them and can be used as a model.

## The seven rules

1. **Every claim rests on a number, a table or a figure.**
   Not "RWLS performs well", but how much, on which instances, and where the reader can see it.

2. **One term per concept, never a synonym.**
   The fixed terms are listed in `notation.tex`: element, subset, cover, instance, run, budget,
   reference value, gap. The same rule holds for symbols: always the macros of `notation.tex`.

3. **"We" for what we chose or did.**
   "We stop the search when..." rather than "The search is stopped when...".
   The passive is fine when the actor does not matter.

4. **One paragraph = context, content, conclusion, about one idea.**
   The first sentence links to what came before, the last one says what follows from the paragraph.
   No closing sentence that repeats the paragraph.

5. **Plain verbs.**
   Use is, has, uses, shows, reaches, fails. Avoid: delve, underscore, showcase, crucial, pivotal,
   intricate, comprehensive, notably, "it is worth noting", "plays a key role", "serves as".

6. **Failures and refuted hypotheses are written as clearly as successes.**
   "H1a is refuted: branch and bound v2 is faster than dynamic programming on 170 of the 180 instances."
   (invented numbers)

7. **Form.**
   - No em dash (use a comma, a colon or parentheses).
   - Bold only in headings and table headers.
   - Lists only for real lists (parameters, steps). Results are written as prose.
   - A caption says what is plotted (axes, number of runs, meaning of the error bars).
     The conclusion goes in the text.

## Mathematics

- Never start a sentence with a symbol: "The set $S_j$ covers..." rather than "$S_j$ covers...".
- Write "for all", "implies", "there exists" in words, not with symbols.
- The sentence should still read well if a formula is replaced by "blah".
- No superlatives about our own work.

## Numbers

- Numbers in the report come only from the main runs, never from the trial CSV or a personal machine.
- Tables are cited at the start of a sentence, followed by what they show: "Table 5 shows that...".
- Present tense for what a table or figure shows, past tense for what we ran.

## Example (the numbers are invented)

Avoid:
> Notably, RWLS demonstrates remarkable performance across all benchmark families,
> underscoring the crucial role of row weighting.

Write:
> RWLS reaches the reference value on 21 of the 26 benchmarks (Table 5). On the six CYC
> instances, its mean gap is 0.4%, against 12% for greedy.

## Before the archive

- `grep -rn "towrite" sections/` must return nothing.
- `grep -rn "TODO" sections/` must return nothing.

## Sources of these rules

- G. D. Gopen, J. A. Swan. The science of scientific writing. American Scientist 78(6), 1990.
- B. Mensh, K. Kording. Ten simple rules for structuring papers. PLOS Computational Biology 13(9), 2017.
- D. E. Knuth, T. Larrabee, P. M. Roberts. Mathematical Writing. MAA Notes 14, 1989.
- D. Kobak et al. Delving into ChatGPT usage in academic writing through excess vocabulary. arXiv:2406.07016.
- Wikipedia: Signs of AI writing (WikiProject AI Cleanup).
