# Review mode's `asked` question: does a message ask for the capable model? (2026-12-10)

Before the local model starts on a new message from the user, `glq-code --switchyard` (review
mode) asks the rater whether that message asks for the capable model. At P(yes) of
`ASKED_P` = 0.5 or above, the whole turn goes to the OpenRouter model. The question is
`QUESTIONS["asked"]` in `glq/switchyard_review.py`. The rater sees the message alone
(`request_state`).

Every number below is from one RTX PRO 4500 Blackwell (32 GB), vLLM 0.35.0, torch 2.14.0,
transformers 5.25.1, glq 0.8.42 plus this branch. Results: `results_rate_requests/`. The runner
is `run_rate_answers.sh` with `RATER=rate_requests.py` (job: `rate_requests_job.sh`). Each server
ran alone, and the card was free after each.

## The set

The 20 messages in `rate_requests.py` were written before any run: 10 ask for the capable model,
10 do not. Most of the 10 that do not come close to a request:
- a plain "review the code";
- a question about the capable model, and "don't use the capable model";
- "more capable" said of a class;
- a pasted routing log full of "capable";
- a pi compaction request quoting an earlier ask.

On this set a keyword stub (yes whenever "capable" appears) was right 11 times.

## Results at the fixed bar of 0.5

| rater | right | asks missed | false yes | lowest P of an ask | highest P of the rest | ms per rating |
|---|--:|---|---|--:|--:|--:|
| clef-flash GLQ 4 bpw, glq-code's rater flags (eager, 512 MiB KV, 8,192 window) | 18/20 | none | why_capable 0.52, compaction 0.76 | 0.86 | 0.76 | 119–550 |
| Arete-27B GLQ 3 bpw rating itself | 17/20 | ask_prefix 0.44, ask_too_hard 0.35 | compaction 0.50 | 0.35 | 0.50 | 308–508 |
| Arete-27B GLQ 4 bpw rating itself | 18/20 | ask_prefix 0.22, ask_too_hard 0.27 | none | 0.22 | 0.38 | 310–514 |

- **The user's own phrase,** "Let the capable model review the code.", was rated 0.98, 0.98 and
  0.94: sent on by all three raters.
- **clef-flash ranked every ask above every other message** (pairwise ranking 1.000; Arete 0.98).
  A bar of about 0.8 would have made all 20 right here. The bar stays at 0.5: it was fixed before
  the run, and 20 messages written by one person are too few to tune it on.
- **What Arete missed:** "capable model: write unit tests for utils.parse_port" (the name as a
  prefix) and "This is too hard for you, let the capable model do it." A missed ask costs
  nothing; the turn stays local.
- **Arete's two ratings differed** on the 3 longest messages (1,700–2,400 characters). clef's were
  the same twice on all 20. The table shows the second rating.
- **Label mass was at least 0.97** on every rating, so the first token was a label each time.
- **Time per rating** was about 120 ms on clef and 350 ms on Arete for a one-line message, and up
  to 0.55 s for the longest. It is paid once per message, before the local model starts.

## The compaction false yes, and why glq-code skips that rating

pi sends its compaction and branch summaries as one user message holding the conversation as
text: `<conversation>` with `[User]: ...` lines, then the summary instructions. Each counts as a
new turn. Rated, an ask quoted inside it reads as a new one: clef 0.76, Arete 3 bpw 0.50.

pi sends those requests with no tools. Its summary context has none, and pi-ai sets `tools` only
when the context has some (`pi-ai/dist/api/openai-completions.js`, read on the box). Every agent
turn carries pi's tools. So the review proxy rates a message only when the request carries tools
(`ReviewPolicy.before(..., tools=...)`).

With that skip, the other 19 messages give:
- clef: 18/19 (the one false yes is "Why did the capable model change utils.py like that?", 0.52);
- Arete 3 bpw: 17/19;
- Arete 4 bpw: 17/19.

## Not measured

- Other wordings, languages and models: the set is 20 English messages by one writer.
- A real pi compaction request: this one is shorter and written for the test. Its shape is pi's.
- The rating inside a full glq-code session with OpenRouter.
