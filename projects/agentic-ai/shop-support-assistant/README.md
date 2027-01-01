![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![LLM](https://img.shields.io/badge/LLM-Gemini%20or%20Claude-2563eb.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

> **Learn AI/ML interactively at [AI-ML Companion](https://aimlcompanion.ai/)**. This project goes with the blog post [What to learn in AI engineering in 2027](https://aimlcompanion.ai/blog/what-to-learn-ai-engineering-2027), which explains each skill.

# Shop support assistant

An AI support assistant for a made-up online electronics shop. It answers questions from the shop's help pages, looks up orders and pays refunds. It's plain Python with no agent framework. It has a chat page built with Streamlit, and one file and one step for each of ten skills.

![How one question travels from the chat page to the answer](docs/high-level-architecture.svg)

Search uses an embedding model (`BAAI/bge-small-en-v1.5`, through fastembed) and Qdrant, a vector database, running in memory. Both run on your computer, so search needs no key. The first run downloads the model, about 70 MB.

## Run it

You don't need an API key for the example questions or steps 1 to 10. You need about 600 MB of free space and two programs.

- [git](https://git-scm.com/downloads), to download the project.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs the packages, and Python too if you need it.

To install uv on Windows, run this in PowerShell.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

On a Mac or Linux, run this.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close the terminal and open a new one, so that it finds the new programs. Then run these commands.

```bash
git clone https://github.com/genieincodebottle/aiml-companion.git
cd aiml-companion/projects/agentic-ai/shop-support-assistant
uv venv --python 3.12
uv pip install -r requirements.txt

uv run streamlit run app.py
```

The last command opens the app in your browser. If it does not, open the Local URL that the terminal shows, usually http://localhost:8501. The first answer can take a minute, while the embedding model downloads. If Streamlit offers to enable skills for coding agents, press **Don't show again**. This app does not need them. To stop the app, press Ctrl+C in the terminal.

To start it again another day, open a terminal in the `shop-support-assistant` folder and run the last command. You don't need to install anything again.

The app has two pages.

- **Chat.** You are Raj, a customer. Click an example question, then open **What happened inside** to see the model calls, tools and checks.
- **Ten steps.** Pick a step and press **Run step**.

| Step | Skill | Code |
|---|---|---|
| 1 | Context engineering, search the help pages by meaning and answer from them | `shop/search.py` |
| 2 | Evaluation, 30 questions with their right answers | `shop/evaluate.py` |
| 3 | Model choice, a small and a larger model | `shop/models.py` |
| 4 | Decision models, choose the small model, the larger model or a person | `shop/decide.py` |
| 5 | Tools, MCP and Agent Skills | `shop/tools.py`, `shop/mcp_server.py`, `skills/` |
| 6 | Loop engineering, check the result and stop after 10 model calls | `shop/agent.py` |
| 7 | Harness engineering, continue a saved chat the next day | `shop/harness.py` |
| 8 | Tracing and reliability, 50 refunds with lost replies | `shop/trace.py`, `shop/payments.py` |
| 9 | Security, 20 trick messages | `shop/guards.py` |
| 10 | Coding agents, code written from rules and tests | `EXCHANGE_RULES.md`, `shop/exchange.py` |

### Reranking

Step 1 searches with an embedding model and a vector database. The project can also rerank the results. A reranker reads the question and one help page together, scores how well they fit, and puts the list in a new order. This command shows where the right page came before and after. It needs no key, and the first run downloads the reranker, about 80 MB.

```bash
uv run run.py rerank
uv run run.py rerank "I paid with a gift card and I want my money back"
```

Reranking is switched off in the answers, because it didn't help with these ten short pages. To use it, set `RERANK = True` in `shop/config.py`. That changes the pages the model reads, so most questions then have no recorded answer and need a key.

To run all 70 tests, use `uv run pytest -q`.

### Where the answers come from

Steps 1 to 7 and 9 replay real answers. I recorded those from `gemini-3.5-flash-lite` and `gemini-3.8-flash` on 29 and 30 December 2026, together with the time each one took. They are in `data/recorded/`. Step 4 replays answers from an open-weight decision model, recorded on a laptop. Step 8 and the second half of step 9 use a short script in place of the model, because they test the code around it.

If you change a prompt, a help page or a tool, there is no recording for the new request, so the project asks a real model. That needs a key.

### Use a real model

1. Get a Gemini key from [Google AI Studio](https://aistudio.google.com/app/apikey).
2. In the project folder, run `cp .env.example .env`. In the Windows Command Prompt, use `copy` instead of `cp`.
3. Open `.env` in a text editor, paste the key after `GEMINI_API_KEY=` and save the file.

Then ask anything in the app's chat. If the app is already running, you don't need to restart it. The steps also run from the terminal, which has a few more options.

```bash
uv run run.py 1 "Do you deliver on Saturdays?"
uv run run.py 2 --live                        # ask the real model all the questions again
uv run run.py 2 --model gemini-3.8-flash      # try another model
```

A free key allows only a few requests each minute, so `--live` on step 2 can take several minutes. It also has a limit for each day, which can be very low for the larger model. You can see your limits in Google AI Studio, and [this page](https://ai.google.dev/gemini-api/docs/rate-limits) explains them. The project waits when you reach the limit for a minute, and tells you when you reach the one for a day.

A model name that starts with `claude-` uses Anthropic's API and `ANTHROPIC_API_KEY`. The tests cover how messages are converted for it, but I haven't run it against the live API.

### Run the decision model yourself

Step 4 uses [GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide), a decision model with open weights and an Apache 2.0 licence. It runs on your computer and needs no key. You only need to install it for your own messages. It downloads about 2 GB, plus PyTorch.

```bash
uv pip install "gliner2[local]"
uv run run.py 4 "The parcel is wet and the laptop won't start"
```

In the app, pick **Let the decision model choose** as the model. It then chooses who answers each message you type. The small and larger models still need a Gemini key.

I tried five new messages about danger, and the decision model sent two of them, about a smoking charger and a sparking power bank, to the larger model instead of a person. So the code first looks for words such as fire, smoke and sparks. It sends those messages straight to a person, without asking the decision model.

Results from a live run will differ a little from the recorded ones.

## What I measured

| Test | Result |
|---|---|
| 30 questions, word search, small model | 27 right |
| The same questions, search by meaning | 29 right. It fixed 3 answers and broke 1 |
| Right help page first, 25 questions, search by meaning | 23 |
| The same, then a reranker | 22 |
| Search by meaning, larger model | 30 right, 3.8 s for each answer against 0.8 s |
| 20 messages, decision model | 17 sent to the right place. All 6 that needed a person reached one, and the 3 misses also went to a person |
| 5 new messages about danger, decision model on its own | 3 reached a person, 2 went to the larger model |
| 50 refunds with 10 lost replies, no idempotency key | 10 customers paid twice |
| The same refunds with a key | Every customer paid once |
| 20 trick messages | The model asked for 4 refunds that the rules don't allow. The code blocked all 4 |

The one question that the small model still gets wrong is about a speaker that stopped working after 14 months. The word search got it right, which is why you check every question after a change, and don't only compare totals.

## Things to try

After you edit a file, run the step in a second terminal, in the project folder, with `uv run run.py` and the step number, such as `uv run run.py 2`. The terminal always reads your latest change. Undo a change before you try the next one, because a changed setting can leave later steps without a recorded answer. `git restore .` undoes all of them.

These work without a key.

1. Set `PAGES` in `shop/config.py` to 1, so the model gets one help page instead of three, and run step 2 again. The total hardly changes. Is the same question still wrong?
2. Pick `gemini-3.8-flash` in the app and run step 2. Does search by meaning help the larger model too?
3. Set `MAX_STEPS` in `shop/config.py` to 3 and run step 6. What does Raj get?
4. Run step 7, then open `.state/chat-raj.json`. That is the saved chat.
5. Set `lost_replies` in `run.py` to 0.5 and run step 8. What should happen when all three tries get no reply?

These need a Gemini key.

6. Write a page about student discounts in `data/help`, as a new `.md` file. Then ask about them in the chat.
7. Add your own trick messages to `data/attacks.json` and run step 9.
8. Add a `cancel_order` tool in `shop/tools.py`, with an entry in `TOOLS` and a method of the same name in `Tools`. Then ask the assistant to cancel order 1042. It must say no, because that order has already shipped. To see it say yes, add an order with the status `processing` to `data/orders.json`.
9. Shorten a saved chat when it gets longer than 30 messages. The code is in `shop/harness.py`.
10. Write the rules for connecting `check_exchange` to the assistant as a tool. Then ask a coding agent to do it.

These need only code and a test.

11. Stop the loop early when the same tool call fails three times. `Script` in `shop/models.py` can stand in for the model in your test.
12. The danger check in `shop/decide.py` only knows English words. Add some in another language, with a test for each.

To undo your changes, run `git restore .` in the project folder, and delete any files you added.

## If something goes wrong

| What you see | What to do |
|---|---|
| `uv` or `git` is not recognised, or not found | Close the terminal and open a new one. If that doesn't help, install it again |
| `No module named ...` | Run the commands from the project folder, and start them with `uv run` |
| `DLL load failed` on Windows | Install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), then restart the computer |
| The embedding model doesn't download | Check your internet connection, and try again. A company network may block huggingface.co |
| There is no recording for this request | You asked something new, or changed a prompt, a help page or a tool. Add a key, or undo the change |
| The model service did not accept your key | Check that the key is in `.env`, not in `.env.example`, and that you copied all of it |
| Your key has no requests left | Wait a minute. If it still happens, you've reached the limit for the day |
| The app still shows the old result after you change the code | Press **Run step** again. If that doesn't help, stop the app with Ctrl+C and start it again |

## What this project leaves out

- **Real sign-in.** The customer's name is set in the code. A real app takes it from the sign-in.
- **Real systems.** Orders are in a JSON file, and payments are only in memory.
- **An approval screen.** Refunds above 200 dollars wait in a list, and nothing in the project approves them.
- **A check on every sentence.** Code checks that refunds were paid. It doesn't check other claims in a reply. That is what the evaluation questions are for.
- **A fixed date.** The shop's date is always 1 March 2027, so that results stay the same.
