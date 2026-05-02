---
title: VN Stock Chatbot
emoji: 📈
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "6.13.0"
app_file: app.py
pinned: false
python_version: "3.11"
---

# VN Stock Chatbot

## 1. Overview
This is a Vietnamese stock market AI chatbot where users can get information
about companies, indexes, and macroeconomic metrics. The app's outputs are
built on the vnstock API for live price data, the World Bank API for
macroeconomic indicators, and Gemini 2.5 Flash as the language model that
interprets and explains the data. The app is live on HuggingFace Spaces:
https://huggingface.co/spaces/AnLe1504/vn-stock-chatbox

---

## 2. The Problem
This project started from my own desire to invest in the Vietnamese stock
market — but I had no idea where to begin. Most tools are in Vietnamese,
scattered across multiple sources, and offer no synthesis or explanation.
This is when I came up with the idea of building a bilingual AI (Vietnamese
and English) focused specifically on the Vietnamese market, so that people
like me can get answers in plain language instead of digging through raw
data. One real example is my dad, who actively invests in the market but
has no idea what AI is or how much it could help him. This chatbot is one
small step toward showing him — and others like him — how AI can make
investing more accessible.

---

## 3. How It Works

```
┌──────────────────────────────────────────────────────┐
│                      User                            │
└─────────────────────┬────────────────────────────────┘
                      │ types question
                      ▼
┌──────────────────────────────────────────────────────┐
│               Gradio ChatInterface                   │
│               (app.py — web UI)                      │
└─────────────────────┬────────────────────────────────┘
                      │ calls chat()
                      ▼
┌──────────────────────────────────────────────────────┐
│         LangChain Agent  (agent.py)                  │
│         LLM: Gemini 2.5 Flash                        │
│         Memory: LangGraph MemorySaver (thread_id)    │
│                                                      │
│   reads tool docstrings → decides which tool to call │
└────────┬────────────────┬────────────────┬───────────┘
         │                │                │
         ▼                ▼                ▼
┌────────────────┐ ┌─────────────┐ ┌──────────────────┐
│   Tool 1       │ │   Tool 2    │ │     Tool 3        │
│ get_stock_price│ │get_macro_   │ │search_market_     │
│                │ │data         │ │knowledge          │
│ vnstock library│ │World Bank   │ │FAISS vector store │
│ KBS quote feed │ │REST API     │ │(RAG — docs/)      │
│ OHLCV data     │ │GDP, CPI,    │ │vn_market_rules    │
│                │ │unemployment │ │vn_sector_overview │
└────────────────┘ └─────────────┘ └──────────────────┘
```

The agent does not use hard-coded if/else routing. Instead, the Gemini model
reads the plain-English docstring of each tool and decides which one matches
the user's question. If the first tool's output raises a follow-up question,
the agent can call a second tool before returning its final answer.
Conversation memory is stored in a LangGraph MemorySaver, keyed by thread ID,
so the agent remembers prior messages within a session.

---

## 4. Sample Conversations

**Tool 1 — Live stock price**
> User: What is VCB's price this week?

> Bot: VCB's price this week (2026-04-24 to 2026-05-01) saw a decrease of
> 1.32%, closing at 59.80. The stock traded between a high of 63.00 and a low
> of 59.50, with an average daily volume of 8,636,633 shares.

---

**Tool 2 — Macroeconomic data**
> User: What is Vietnam's current GDP growth rate?

> Bot: Vietnam's GDP growth rate was 7.09% in 2024.

---

**Tool 3 — Market knowledge base (RAG)**
> User: What is the current market outlook for the technology sector?

> Bot: The technology sector in Vietnam is driven by companies like FPT, which
> specializes in offshore software development for Japan and the US markets.
> FPT's growth is closely tied to its billable headcount, with FPT University
> serving as a key talent pipeline. The retail segment, represented by Mobile
> World Group (MWG), also reflects a strong consumer technology market.

---

**Multi-turn memory — agent remembers context across messages**
> User: What is VCB's price this week?

> Bot: VCB's price remained stable this week, closing at 59.80 on both
> April 25th and May 2nd, showing no percentage change. The stock traded
> within a range of 59.50 to 61.50, with an average daily volume of
> approximately 6.8 million shares.

> User: How does that performance tell us about the banking sector?

> Bot: VCB's stable performance this week doesn't provide enough information
> to draw conclusions about the entire banking sector on its own. However, the
> banking sector is a significant part of the Vietnamese market, accounting for
> approximately 35% of total market capitalization. Interest rate changes by
> the State Bank of Vietnam directly impact the sector's profitability —
> when the SBV cuts rates, it generally benefits banking and real estate stocks
> through expanded margins and more affordable mortgages.


---

## 5. How to Run

**Option A — Live demo (no setup required)**
Visit: https://huggingface.co/spaces/AnLe1504/vn-stock-chatbox

**Option B — Run locally**

1. Clone the repository:
   ```bash
   git clone https://github.com/AnLe1504/vn-stock-chatbot.git
   cd vn-stock-chatbot
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root:
   ```
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```
   Get a free Gemini API key at: https://aistudio.google.com/apikey

4. Build the FAISS knowledge base (one-time setup):
   ```bash
   python ingest_docs.py
   ```

5. Start the app:
   ```bash
   python app.py
   ```

6. Open your browser to: `http://127.0.0.1:7860`

---

## 6. Target Users

**Retail investors in Vietnam** — someone like my dad, who actively trades
Vietnamese stocks but wants plain-language explanations of price movements and
macro conditions without switching between multiple sites.

**Foreign analysts and fund managers** — investors researching Vietnam as an
emerging market who need quick answers about market rules, foreign ownership
limits, and sector overviews in English.

**Students and researchers** — anyone studying Southeast Asian economics or
emerging markets who needs a bilingual tool that connects live data with
contextual explanations.
