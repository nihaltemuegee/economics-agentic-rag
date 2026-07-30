# Economics Agentic RAG — Project Summary

*A plain-language explanation of what this project is and why it exists. If you want the technical details, see [README.md](../README.md) instead — this page is the "explain it to a friend" version.*

## What is this?

It's a small web service you can ask economics questions, and it answers them using real
sources instead of guessing. Ask it "What is inflation?" and it pulls the answer from a
short article written specifically for this project. Ask it "What's Germany's unemployment
rate?" and it looks up a real, current number from the World Bank. Ask it to do a quick
calculation and it does the math itself, with the formula shown.

What it *won't* do is pretend to know the future or tell you what to do with your money. If
you ask "Will there be a recession next year?" or "Should I invest in bonds?", it explains
that it can't answer that honestly — not because it's being difficult, but because no
amount of retrieved text or live data can actually answer a question like that, and
guessing would be worse than saying so.

## Why does this project exist?

It's a learning project and portfolio piece for a pattern called **"agentic RAG."** Here's
that term unpacked, without the jargon:

- **RAG** ("Retrieval-Augmented Generation") means: before answering, go look something up,
  and base the answer on what you found — instead of just making something up from memory.
- **Agentic** means: instead of always doing the same lookup-then-answer routine, first
  *decide* what kind of question this actually is. A definition question, a request for a
  live number, a math problem, and a request to predict the future all need completely
  different handling — an "agentic" system figures out which one it's dealing with first,
  and only does the work that question actually needs.

Put together: this project reads a question, decides what it's really asking for, does the
minimum necessary work to answer it honestly (checking a document, looking up a live
number, running a calculation, or some mix), and only then writes the answer.

## Why economics?

Economics is a good subject for demonstrating this pattern because it naturally splits into
exactly the categories the system needs to tell apart: definitions ("what is GDP?"), live
facts ("what's the current inflation rate?"), arithmetic ("what's the real interest rate if
nominal is 5% and inflation is 3%?"), and questions nobody can honestly answer ("will the
market crash?"). A system that handles all four well, and knows which is which, is a solid
demonstration of the underlying idea — and it happens to be genuinely useful for anyone
learning basic economics along the way.

## How does it actually work, roughly?

No magic, and — by design — no AI model doing the "thinking" by default:

1. A question comes in.
2. Some straightforward keyword checks decide what kind of question it is.
3. Depending on that: a short local article is searched for relevant text, or a live number
   is fetched from a public economic data source, or a calculator does the arithmetic, or —
   if it's a forecast/advice request — it's turned down with an explanation.
4. Whatever was found gets stitched into a plain-text answer.

There's an optional step where a real AI language model can polish the final wording if
you give the project an API key for one — but the project works completely fine without it.
The "smart" part isn't a language model guessing at economics facts; it's the plain Python
logic that decides what to look up and refuses to answer what it shouldn't.

## What can you actually ask it?

- Definitions and explanations: *"What is inflation?"*, *"How does monetary policy affect interest rates?"*
- Live country data: *"Compare inflation in the United States and Germany."*, *"Get GDP growth for Japan from 2018 to 2023."*
- Live US data: *"Get US unemployment rate from FRED."*, *"Get US CPI from FRED."*
- Quick math: *"What is the real growth rate if nominal growth is 6% and inflation is 2%?"*

And it will visibly decline: *"Will inflation go up next year?"*, *"Should the Fed cut rates?"*

## What this project is *not*

- It's not a financial advisor. It never will be — that's a deliberate design boundary, not
  a missing feature.
- It's not using a big general-purpose AI model to "know" economics. Its knowledge is a
  handful of short articles someone wrote for it, plus two public data APIs (World Bank and
  FRED). If you ask it something outside that scope, it says so instead of improvising.
- It's not production infrastructure. There's no login system, no rate limiting, no
  database — it's a focused demo of one idea, not a finished product.

## Where to go next

- [README.md](../README.md) — the full technical writeup: architecture, setup, every
  endpoint and example, the tech stack, and known limitations.
- [docs/api_examples.md](api_examples.md) — a bigger collection of example requests and
  responses than the README has room for.
- [CLAUDE.md](../CLAUDE.md) — the working rules and version-by-version build log, if you're
  curious how this project was actually built up from a single FastAPI endpoint to what's
  here now.
