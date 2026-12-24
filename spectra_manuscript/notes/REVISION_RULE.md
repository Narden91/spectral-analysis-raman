# Revision rules

These rules govern every change made to the manuscript in response to reviewer comments.

## Files

- `revision_note_R1.tex`: the comments and the reply to each comment.
- `main_R1_red.tex`: the working manuscript. Mark every change with `\textcolor{green}{...}`.
- `main_R1_black.tex`: the clean manuscript. Generate it from the red file at the end. Do not edit it by hand.
- `DECISION_LOG.md`: every decision and every modification, with when, comments, decision, why, where, what was done and how it was verified.

## Rules

1. **One comment at a time.** Address one comment, finish its reply, then move to the next comment.
2. **Group overlapping comments.** Before you edit, check whether other comments (from any reviewer or the editor) touch the same point or passage. If they do, address them together and find the best compromise. Check that a fix for one comment does not break another comment.
3. **Choose the smallest effective change.** Prefer the most surgical, effective and academic solution. Change a sentence before a paragraph, and a paragraph before a section. Do not rewrite text that the comment does not concern.
4. **Plan before you edit.** Read the comment. Read the relevant part of the tex file. Propose a plan (what changes, where, why) and wait for approval before you edit.
5. **Keep the narrative flow.** Read the text before and after each change. Fix transitions, cross-references, terminology and repeated content so that the passage reads as one argument.
6. **Report each change in the reply.** For each comment, the reply in the revision note states:
   - what was changed;
   - where it was changed (section or subsection, and table, figure or equation number if relevant);
   - a brief quote of the new text.
7. **Log every decision and change.** After each modification of the red file, and after each decision (including scope, metric and experiment choices), add an entry to `DECISION_LOG.md`. State when, which comments, what was decided and by whom, why (with rejected options), where, what was done (brief quote), and how it was verified. Never delete entries; mark reversed decisions as superseded.

## Markup conventions

- Wrap new or changed text in `\textcolor{green}{...}`. The preamble defines a dark, readable green.
- The red, violet, and blue marks used until 2026-12-23 were removed. Colored copies are in `archive/colored_R1_2026-12-23/`.
- Do not put a paragraph break inside `\textcolor{green}{...}`. Use one `\textcolor` per paragraph.
- For floats, tables and long environments, use `{\color{green} ...}` inside the environment.
- Delete removed text. Do not keep it struck through. Report the deletion in the reply.
- Do not change values, results or claims without evidence from the analysis outputs.
- Check that the red file compiles after each comment.

## Reply conventions

- Thank the reviewer once per report, not in every reply.
- Lead with the action taken. Then give the location and the quote.
- If you do not follow a suggestion, say so politely and give the reason, with evidence or a citation.
- Keep reply terminology consistent with the manuscript.
