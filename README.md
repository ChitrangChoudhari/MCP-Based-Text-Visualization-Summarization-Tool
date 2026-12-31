# MCP-Based Text Visualization & Summarization Tool

A [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) server and terminal chat client that turn documents into summaries and visuals. Point it at a file, ask for what you want in plain English, and the model picks the right tool.

## Tools

| Tool | What it does | Output |
|---|---|---|
| `read_file` | Extracts text from `.txt`, `.md`, `.pdf`, `.docx`, `.csv`, `.xlsx`, `.pptx` | Text |
| `summarize_text` | Summarizes text with a model on OpenRouter (first 12,000 characters) | Text |
| `generate_wordcloud` | Draws a word cloud | PNG |
| `generate_lda` | Finds topics with Latent Dirichlet Allocation | Interactive HTML |
| `generate_flowchart` | Draws a flowchart from a list of steps, including decisions | PNG |
| `generate_concept_map` | Maps frequent terms and how they relate (pattern matching, no API call) | Interactive HTML |

Generated files are saved in `outputs/`.

## How it works

```
You ──> client.py ──> OpenRouter (chooses a tool)
             │
             └── MCP over stdio ──> server.py ──> outputs/
```

`client.py` starts `server.py`, reads its tool list and passes it to the model. When the model requests a tool, the client runs it through MCP and returns the result.

## Getting started

### Requirements

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/) (the client uses it to start the server)
- An [OpenRouter](https://openrouter.ai/) API key
- [Graphviz](https://graphviz.org/download/) installed on your system, for flowcharts

### Installation

```bash
git clone https://github.com/ChitrangChoudhari/MCP-Based-Text-Visualization-Summarization-Tool.git
cd MCP-Based-Text-Visualization-Summarization-Tool

uv sync
uv add openai python-dotenv numpy matplotlib pypdf python-docx pandas openpyxl python-pptx wordcloud scikit-learn pyLDAvis graphviz
```

The `uv add` step is needed because `pyproject.toml` doesn't yet list all the packages the code imports.

### Configuration

Create a `.env` file in the project folder:

```env
OPENROUTER_API_KEY=your_key_here
```

For summaries, the server also needs this key. Add these two lines near the top of `server.py`:

```python
from dotenv import load_dotenv
load_dotenv()
```

### Run

```bash
uv run client.py server.py
```

Type `quit` to exit.

## Example prompts

```
Summarize report.pdf in about 150 words
Make a word cloud from notes.docx
Find 4 topics in article.txt
Create a concept map of slides.pptx
Draw a flowchart: start, read input, check if valid, process or show an error, end
```

Relative file paths are read from the project folder.

## Using the server with other MCP clients

The server works over stdio, so other MCP clients can use it. A typical configuration:

```json
{
  "mcpServers": {
    "visualizer": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/project", "run", "server.py"],
      "env": { "OPENROUTER_API_KEY": "your_key_here" }
    }
  }
}
```

## Models

| Used for | Model | Set in |
|---|---|---|
| Chat and tool selection | `openai/gpt-oss-20b:free` | `client.py` (`OPENAI_MODEL`) |
| Summaries | `openai/gpt-oss-120b:free` | `server.py` (`summarize_text`) |

Free models on OpenRouter have rate limits and can be withdrawn. If requests fail, choose another model that supports tool calling.

## Project structure

```
├── server.py        # MCP server and tools
├── client.py        # Terminal chat client
├── main.py          # Placeholder, not used
├── pyproject.toml   # Project metadata
└── outputs/         # Generated files
```

## Limitations

- The client doesn't remember earlier messages, so include everything in one request.
- Scanned PDFs have no extractable text, as there is no OCR.
- For Excel files, only the first sheet is read.
- Concept maps and word clouds are designed around English text.
- Text sent for chat or summaries goes to OpenRouter, so avoid confidential documents.
