# loopy

loopy is a small coding agent for the terminal. You run it inside a
project folder, type what you want, and it works in a loop: the model
answers, calls tools to read files, edit them or run commands, looks at
the results and keeps going until it is done.

It talks to any OpenAI-compatible chat completions API (OpenAI,
OpenRouter, Gemini, Ollama, llama.cpp, vLLM and so on) and to Anthropic's
own Messages API. The model has to support tool calls. See
[Supported models](#supported-models).

I wrote it to understand how tools like this work. It is meant to be small
enough to read in an evening. Since 1.0 the config file, the flags and
the slash commands stay compatible within the 1.x versions.

![loopy reads app.py, shows a diff, asks before editing and running it](docs/demo.gif)

The recording is of the real binary against a fake local model server, so
it always shows the same run. `docs/demo.cast` is the same session for
`asciinema play`.

## Install

loopy needs Python 3.10 or newer. It runs on Linux, macOS and Windows.

loopy is not on PyPI. Install it from GitHub with
[uv](https://docs.astral.sh/uv/):

```sh
uv tool install git+https://github.com/sinachaichi/loopy.git
```

or with [pipx](https://pipx.pypa.io):

```sh
pipx install git+https://github.com/sinachaichi/loopy.git
```

Both put the `loopy` command on your PATH in its own environment. From a
checkout of this repo, `uv tool install .` and `pipx install .` work the
same way, and `uvx --from . loopy` runs it without installing.

## Quick start

```sh
cd ~/code/some-project
loopy
```

The first time, loopy asks a few questions:

```
Provider (openai or anthropic) [openai]:
Model: gpt-4o-mini
Base URL [https://api.openai.com/v1]:
API key:
```

The key is not shown while you type. After that you get a prompt:

```
> add a --verbose flag to cli.py and update the tests
```

You can also run a single request and exit:

```sh
loopy -p "explain what src/main.py does"
```

## Usage

```
loopy                  start the interactive session
loopy -p "PROMPT"      run one request and exit
loopy config           set provider, model, base URL and API key again
loopy --yes            do not ask before writing files or running commands
loopy --max-steps N    stop after N model replies per request (default 25)
loopy --version
```

Commands inside the session:

| command | what it does |
|---|---|
| `/help` | list commands |
| `/clear` | forget the conversation so far |
| `/model` | show the model, `/model NAME` switches for this session |
| `/exit` | quit, Ctrl+D works too |

Ctrl+C while the agent works stops the current request and brings the
prompt back. The interrupted request is dropped from the conversation.

After each request loopy prints how many tokens it used, if the server
reports it. Anthropic always does, OpenAI-compatible servers sometimes.

## Configuration

Settings are stored in `config.toml` in your user config folder:

- Linux: `~/.config/loopy/config.toml`
- macOS: `~/Library/Application Support/loopy/config.toml`
- Windows: `%APPDATA%\loopy\config.toml`

```toml
provider = "openai"
model = "gpt-4o-mini"
base_url = "https://api.openai.com/v1"
api_key = "sk-..."
```

`provider` is `openai` (the default, for any OpenAI-compatible server) or
`anthropic`. For `anthropic` the base URL can be left out.

On Linux and macOS the file is created with mode 600, so only your user
can read it.

Environment variables override the file, one field at a time:

| variable | field |
|---|---|
| `LOOPY_PROVIDER` | provider |
| `LOOPY_MODEL` | model |
| `LOOPY_BASE_URL` | base_url |
| `LOOPY_API_KEY` | api_key |

If the model, key and (for `openai`) the base URL are set this way, loopy
does not need a config file at all. This is handy for a local server:

```sh
LOOPY_MODEL=qwen2.5-coder LOOPY_BASE_URL=http://localhost:8080/v1 \
LOOPY_API_KEY=none loopy
```

## Supported models

There are two providers:

- `openai` works with any server that speaks the OpenAI chat completions
  API with streaming and tool calling.
- `anthropic` uses Anthropic's native Messages API.

Some example configs. Replace the model names with whatever you use.

OpenAI:

```toml
provider = "openai"
model = "<model, e.g. gpt-4o>"
base_url = "https://api.openai.com/v1"
api_key = "<your OpenAI key>"
```

OpenRouter:

```toml
provider = "openai"
model = "<vendor/model, e.g. qwen/qwen-2.5-coder-32b-instruct>"
base_url = "https://openrouter.ai/api/v1"
api_key = "<your OpenRouter key>"
```

Ollama, running locally:

```toml
provider = "openai"
model = "<local model, e.g. qwen2.5-coder:14b>"
base_url = "http://localhost:11434/v1"
api_key = "ollama"
```

Gemini, through Google's OpenAI-compatible endpoint:

```toml
provider = "openai"
model = "<model, e.g. gemini-2.0-flash>"
base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
api_key = "<your Gemini API key>"
```

Anthropic:

```toml
provider = "anthropic"
model = "<model, e.g. claude-sonnet-4-5>"
api_key = "<your Anthropic key>"
```

To be honest about it: small local models without good tool calling will
not work well. They answer in plain text instead of calling tools, send
broken JSON, or loop on the same call. A 7B model is mostly frustrating.
Bigger coder models do a lot better.

## Tools

| tool | asks first | what it does |
|---|---|---|
| `read_file` | no | read a text file with line numbers |
| `list_dir` | no | list a folder |
| `glob` | no | find files by pattern, like `src/**/*.py` |
| `grep` | no | search file contents with a regex |
| `write_file` | yes | create or overwrite a file |
| `edit_file` | yes | replace an exact piece of text in a file |
| `run_command` | yes | run a shell command in the project folder |

## How it works

```mermaid
flowchart TD
    prompt([User prompt]) --> model[Provider streams a reply from the model]
    model --> calls{Tool calls?}
    calls -- no --> answer([Final answer])
    calls -- yes --> kind{Writes files or<br/>runs a command?}
    kind -- no --> run[Run the tool]
    kind -- yes --> ask{Allowed?<br/>prompt, always, or --yes}
    ask -- yes --> run
    ask -- no --> denied[Error result: denied]
    run --> result[Tool result goes into the conversation]
    denied --> result
    result --> limit{max steps reached?}
    limit -- no --> model
    limit -- yes --> stop([Stop and say so])
```

Each request runs a small loop:

1. loopy sends the system prompt, the conversation so far and the tool
   schemas to the model, and streams the answer to the terminal.
2. If the answer has no tool calls, the request is done.
3. Otherwise each tool call runs. Calls that change files or run commands
   ask you first. File paths are resolved, following symlinks, and have to
   stay inside the project folder.
4. The tool results go back to the model, and the loop starts again at
   step 1, at most `--max-steps` times.

A few details:

- Ctrl+C drops the whole request from the conversation. A tool call
  without its result would make the next API request fail.
- Rate limits, server errors and network errors are retried with backoff,
  but only before any text was shown. Otherwise you would see it twice.
- The code is a handful of small modules. `providers/` talks to the
  model API, `agent.py` runs the loop, `tools/` has the tools,
  `ui.py` and `repl.py` handle the terminal and `cli.py` wires it all
  together.

## Safety model

loopy runs with your user rights, so it is worth knowing what it does and
does not protect against.

- File tools only work inside the folder you started loopy in. Paths that
  point outside, with `..` or as an absolute path, are refused.
- Before `write_file`, `edit_file` or `run_command`, loopy shows what it
  wants to do and asks. For file changes you see the diff first. You can
  answer yes, no, or always. Always means that tool runs without asking
  until you quit.
- `--yes` turns the questions off. Only use it in a folder you can throw
  away or that is under version control.
- `run_command` is a real shell. A command can do anything your user can
  do, including touching files outside the project. The folder check does
  not apply to commands, only the confirmation does.
- Commands time out after 60 seconds by default and are killed together
  with their child processes.
- Your API key stays in the config file or your environment. It is never
  printed and never sent anywhere except the base URL you configured.

## Limits

- Long tool output is cut to the first and last 10,000 characters.
- There is no automatic summary of old messages. On a long session the
  context fills up; use `/clear` to start fresh.
- Answers are shown as plain text as they stream, not rendered markdown.
- There is one model per session. `/model` switches it, but it has to be
  on the same base URL.
- Only text files in UTF-8 can be read and edited.

## Ideas for later

- A standalone binary, for example with PyInstaller, so Python does not
  need to be installed first.

## Development

To record the demo again you need [agg](https://github.com/asciinema/agg)
on your PATH and loopy installed:

```sh
python scripts/make_demo.py --loopy "$(which loopy)"
```

Tests and checks:

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
