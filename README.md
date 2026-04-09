# Jarvis

Small personal assistant prototype with:

- Gemini as the reasoning model
- SQLite as local long-term memory
- selective retrieval instead of replaying the whole chat every turn
- a simple memory graph built from overlapping concepts

## What this version does

- runs as a local CLI app
- stores every message in `jarvis_memory.db`
- extracts durable memories after each turn
- retrieves only relevant memories for the next answer
- lets you inspect, delete, and browse memories from the terminal

This is the first brain-and-memory slice. Voice can be added on top next.

## Setup

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy the env template and add your Gemini key:

   ```bash
   cp .env.example .env
   export GEMINI_API_KEY="your_api_key_here"
   ```

   On Windows PowerShell:

   ```powershell
   copy .env.example .env
   setx GEMINI_API_KEY "your_api_key_here"
   ```

4. Start Jarvis:

   ```bash
   python main.py
   ```

## Commands

- `/help`
- `/mode fast|balanced|deep`
- `/memories`
- `/show <id>`
- `/graph <id>`
- `/forget <id>`
- `/exit`

## Notes

- Default model: `gemini-2.5-flash`
- Memory is local; only the current prompt plus retrieved memories go to Gemini
- Web browsing is not wired in yet
- Voice input/output is not wired in yet
